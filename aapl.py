"""
deeplob_aapl_office.py — DeepLOB on AAPL, office work (126 features)
=======================================================================
Rebuilt 2026-12-01 from deeplob_gpu_office.py, redoing it using the
current FI-2010 paper-code approach (deeplob_exp.py):

  1) All 126 features: 40 raw LOB + 86 derived (u2-u6) from
     Ntakaris et al. 2018, Table 4, computed INSIDE this file when
     each day's CSV is loaded (no separate derive step, no
     126-feature CSVs). Input is the original 40-column CSVs in
     /var/tmp/ilu762105/aapl_lob_frq10. Widths follow the paper code,
     rescaled for 126: conv1 (1,2) s(1,2): 126 -> 63;
     conv2 (1,2) s(1,2): 63 -> 31; conv3 (1,31): 31 -> 1.
     Temporal (4,1) convs have NO padding, so T goes 100 -> 82 at the
     LSTM, exactly as in the paper code.
  2) (Point 2 of the spec was cut off in chat.) Architecture default is
     the original paper width: 16 conv filters, Inception 32/branch,
     96-dim, LSTM(96,64). --filters 32 gives the paper-code rerun width
     (Inception 64/branch, 192-dim, LSTM(192,64)).
  3) Full LR schedule as in the paper code: Adam lr 1e-2, eps 1e-8,
     weight decay 1e-4, CosineAnnealingLR (T_max=epochs,
     eta_min=lr*0.01), grad clip 1.0, batch 64, CrossEntropyLoss on
     logits, early stopping patience 10 on val Macro-F1, seed 42,
     deterministic CuDNN.
  4) Label = ca_4 + 1, read from the CSV (precomputed upstream, as in
     the Modal run and deeplob_gpu_office.py). ca_4 in {-1, 0, 1} ->
     y in {0, 1, 2} (down/stat/up); rows with a missing ca_4 are
     dropped. ca_4 reverse-engineered Dec 1 from the Mar 3 CSV
     (100% match on 167,903 rows): (mean next 4 mids - mean trailing
     4 mids)/past, theta 4.5e-05. The computed mid-price label rule
     (horizon-average log return) was tried Dec 1 and dropped:
     theta=0.002 gave 100% stationary, theta=2e-05 gave balanced
     labels but the run was noise (val macro-F1 0.27, test 0.19,
     model never predicted stationary; loss ~1.08, i.e. random).
     ca_4 is the label that produced usable Modal results.

Split: --train-days train | --split-day -> 20% val / 99 embargo / test.
Defaults: Mar 3-7 train (5 days), Mar 10 split (Mar 8 is a Saturday,
no trading — the next trading day after Mar 7 is Mon Mar 10).
Normalization: train-days mean/std over the 126 features, applied
to the split day.

Run (on ilc-aqntm-psl01, GPU 6):
  export CUDA_VISIBLE_DEVICES=6
  python deeplob_aapl_office.py \
      --data-dir /var/tmp/ilu762105/aapl_lob_frq10 \
      --out results/deeplob_aapl_results.json

Sample-size check first (loads data, prints window counts and
down/stat/up label counts per split, then exits before training):
  python deeplob_aapl_office.py --dry-run

Class-balanced training sampling (oversamples up/down windows; val/test
stay as-is):
  python deeplob_aapl_office.py --balance ...
"""
import argparse
import json
import os
import random
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import ConcatDataset, DataLoader, Dataset
from sklearn.metrics import accuracy_score, classification_report, f1_score


def parse_args():
    p = argparse.ArgumentParser(description="DeepLOB on AAPL LOB, 126 features (local GPU)")
    p.add_argument("--data-dir", default="/var/tmp/ilu762105/aapl_lob_frq10")
    p.add_argument("--out", default="results/deeplob_aapl_results.json")
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--lr", type=float, default=1e-2)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--patience", type=int, default=10)
    p.add_argument("--filters", type=int, default=16, choices=[16, 32],
                   help="conv filters: 16 = original paper width (96-dim), 32 = paper-code rerun width (192-dim)")
    p.add_argument("--label", default="ca4", choices=["ca4", "ca10"],
                   help="label rule: ca4 = read precomputed ca_4 from CSV (theta 4.5e-05); ca10 = compute in-file, 10 vs 10 mids, at --theta")
    p.add_argument("--theta", type=float, default=4.5e-05,
                   help="threshold for ca10 (ca4 ignores this, it is fixed at 4.5e-05 in the CSV)")
    p.add_argument("--train-days", nargs="+", default=["20250303", "20250304", "20250305",
                                                     "20250306", "20250307"],
                   help="days to train on (default: 5 days, Mar 3-7)")
    p.add_argument("--split-day", default="20250310",
                   help="day split into val/test (default: Mar 10, the next trading day after Mar 7)")
    p.add_argument("--dry-run", action="store_true",
                   help="only load the data and print sample sizes + label counts, then exit")
    p.add_argument("--balance", action="store_true",
                   help="class-balanced training sampling: oversample up/down windows")
    return p.parse_args()


def main():
    args = parse_args()

    # ── Config ────────────────────────────────────────────────────────────
    TRAIN_DAYS = args.train_days
    SPLIT_DAY = args.split_day
    VAL_FRAC = 0.20
    EMBARGO = 99
    SEQ_SIZE = 100
    N_FEATS = 126
    N_CLASSES = 3
    BATCH = args.batch_size
    LR = args.lr
    PATIENCE = args.patience
    MAX_EPOCHS = args.epochs
    SEED = args.seed
    DATA_DIR = args.data_dir

    out_path = args.out
    # Distinct JSON per run: default out gets suffixed with label/theta/filters,
    # so a sweep never overwrites the previous run. An explicit --out is used as-is.
    if out_path == "results/deeplob_aapl_results.json":
        theta_tag = f"{args.theta:g}" if args.label == "ca10" else "4.5e-05"
        out_path = (f"results/deeplob_aapl_{args.label}_theta{theta_tag}"
                    f"_f{args.filters}.json")
    out_dir = os.path.dirname(os.path.abspath(out_path))
    os.makedirs(out_dir, exist_ok=True)
    best_path = out_path.replace("_results.json", "_best.pt")
    if best_path == out_path:
        best_path = os.path.splitext(out_path)[0] + "_best.pt"

    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {DEVICE}")
    if torch.cuda.is_available():
        print(f"CUDA device: {torch.cuda.get_device_name(0)} "
              f"(CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES')})")

    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(SEED)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    # ── Data ──────────────────────────────────────────────────────────────
    def derive_features(df):
        """40 raw -> 126 features: raw + FI-2010 derived u2-u6
        (Ntakaris et al. 2018, Table 4). u7/u8/u9 (18) are NOT included:
        they need message-type counts, which the snapshot CSVs lack."""
        LEVELS = 10
        ap = df[[f"ask_px_{i:02d}" for i in range(LEVELS)]].values.astype(np.float64)
        av = df[[f"ask_sz_{i:02d}" for i in range(LEVELS)]].values.astype(np.float64)
        bp = df[[f"bid_px_{i:02d}" for i in range(LEVELS)]].values.astype(np.float64)
        bv = df[[f"bid_sz_{i:02d}" for i in range(LEVELS)]].values.astype(np.float64)
        raw = df[[c for lv in range(LEVELS) for c in
                  (f"ask_px_{lv:02d}", f"ask_sz_{lv:02d}",
                   f"bid_px_{lv:02d}", f"bid_sz_{lv:02d}")]].values.astype(np.float32)
        out = {}
        # u2 (20): spread & mid-price per level
        for i in range(LEVELS):
            out[f"spread_{i:02d}"] = ap[:, i] - bp[:, i]
            out[f"mid_{i:02d}"] = (ap[:, i] + bp[:, i]) / 2.0
        # u3 (20): price differences across levels
        out["ask_range"] = ap[:, -1] - ap[:, 0]
        out["bid_range"] = bp[:, 0] - bp[:, -1]
        for i in range(LEVELS - 1):
            out[f"dask_{i:02d}"] = np.abs(ap[:, i + 1] - ap[:, i])
            out[f"dbid_{i:02d}"] = np.abs(bp[:, i + 1] - bp[:, i])
        # u4 (4): mean ask/bid price & volume
        out["ask_px_mean"] = ap.mean(axis=1)
        out["bid_px_mean"] = bp.mean(axis=1)
        out["ask_sz_mean"] = av.mean(axis=1)
        out["bid_sz_mean"] = bv.mean(axis=1)
        # u5 (2): summed spread & volume difference
        out["spread_sum"] = (ap - bp).sum(axis=1)
        out["imbalance_sum"] = (av - bv).sum(axis=1)
        # u6 (40): per-step changes (derivative up to constant dt)
        dap = np.zeros_like(ap)
        dav = np.zeros_like(av)
        dbp = np.zeros_like(bp)
        dbv = np.zeros_like(bv)
        dap[1:] = np.diff(ap, axis=0)
        dav[1:] = np.diff(av, axis=0)
        dbp[1:] = np.diff(bp, axis=0)
        dbv[1:] = np.diff(bv, axis=0)
        for i in range(LEVELS):
            out[f"d_ask_px_{i:02d}"] = dap[:, i]
            out[f"d_bid_px_{i:02d}"] = dbp[:, i]
            out[f"d_ask_sz_{i:02d}"] = dav[:, i]
            out[f"d_bid_sz_{i:02d}"] = dbv[:, i]
        derived = np.column_stack(list(out.values())).astype(np.float32)
        return np.concatenate([raw, derived], axis=1)  # (n, 126)

    def compute_ca(df, window):
        """ca_W computed in-file from best mid: fut = mean of next W mids
        m[t+1..t+W], past = mean of trailing W mids m[t-W+1..t],
        R = (fut-past)/past, up/down if |R| > theta. Rows without a full
        fut/past window return NaN and are dropped by the caller."""
        mid = ((df["ask_px_00"].values.astype(np.float64)
                + df["bid_px_00"].values.astype(np.float64)) / 2.0)
        n = len(mid)
        csum = np.concatenate([[0.0], np.cumsum(mid)])
        # mean of m[a..b] inclusive = (csum[b+1]-csum[a]) / (b-a+1)
        fut = np.full(n, np.nan)
        past = np.full(n, np.nan)
        # fut[t] needs t+1..t+W, so t <= n-W-1; past[t] needs t-W+1..t, so t >= W-1
        idx = np.arange(n)
        ok = (idx >= window - 1) & (idx <= n - window - 1)
        fut[ok] = (csum[idx[ok] + window + 1] - csum[idx[ok] + 1]) / window
        past[ok] = (csum[idx[ok] + 1] - csum[idx[ok] - window + 1]) / window
        r = (fut - past) / past
        ca = np.where(r > args.theta, 1.0, np.where(r < -args.theta, -1.0, 0.0))
        ca[~ok] = np.nan
        return ca

    def load_day(date):
        """Load one day: 126 features (derived in here) + label.
        ca4: precomputed ca_4 from the CSV. ca10: computed in-file
        (see compute_ca). Rows with a missing label are dropped."""
        path = os.path.join(DATA_DIR, f"market_data_AAPL_frq_10_{date}_enc_4.csv")
        df = pd.read_csv(path)
        feats = derive_features(df)
        assert feats.shape[1] == N_FEATS, f"expected {N_FEATS} features, got {feats.shape[1]}"
        if args.label == "ca10":
            ca = compute_ca(df, 10)
            print(f"  {date}: ca10 theta={args.theta:g}")
        else:
            assert "ca_4" in df.columns, f"ca_4 missing in {path}"
            ca = df["ca_4"].values.astype(np.float64)
        mask = ~np.isnan(ca)
        if not mask.all():
            print(f"  {date}: dropping {(~mask).sum():,} rows with missing label")
            feats = feats[mask]
            ca = ca[mask]
        y = (ca.astype(np.int64) + 1)  # -1/0/1 -> 0/1/2 (down/stat/up)
        assert set(np.unique(y).tolist()) <= {0, 1, 2}, f"label outside {{-1,0,1}} on {date}"
        return feats.astype(np.float32), y

    train_xs_raw, train_ys = [], []
    for d in TRAIN_DAYS:
        x, y = load_day(d)
        train_xs_raw.append(x)
        train_ys.append(y)
        print(f"  {d}: {len(x):,} rows")

    cat = np.concatenate(train_xs_raw, 0)
    mean = cat.mean(0, keepdims=True).astype(np.float32)
    std = cat.std(0, keepdims=True).astype(np.float32)
    std[std < 1e-8] = 1.0
    scale = lambda x: ((x - mean) / std).astype(np.float32)
    train_xs = [scale(x) for x in train_xs_raw]

    x5, y5 = load_day(SPLIT_DAY)
    x5 = scale(x5)
    n5 = len(x5)
    ve = int(VAL_FRAC * n5)
    val_x, val_y = x5[:ve], y5[:ve]
    test_x, test_y = x5[ve + EMBARGO:], y5[ve + EMBARGO:]
    print(f"  {SPLIT_DAY}: val={len(val_x):,}  test={len(test_x):,}  (embargo={EMBARGO})")

    # ── Dataset ───────────────────────────────────────────────────────────
    class LOBDataset(Dataset):
        def __init__(self, x, y):
            self.x = torch.from_numpy(x)
            self.y = torch.from_numpy(y)

        def __len__(self):
            return len(self.x) - SEQ_SIZE + 1

        def __getitem__(self, i):
            return self.x[i:i + SEQ_SIZE].unsqueeze(0), self.y[i + SEQ_SIZE - 1]

    nw = 0  # local LOBDataset cannot be pickled by DataLoader workers
    kw = dict(num_workers=nw, pin_memory=torch.cuda.is_available(),
              persistent_workers=(nw > 0))
    train_ds = ConcatDataset([LOBDataset(x, y) for x, y in zip(train_xs, train_ys)])
    if args.balance:
        # Window labels, not row labels: dataset window i has label y[i+SEQ_SIZE-1],
        # and the dataset is shorter than the row count by SEQ_SIZE-1 per day.
        # Building the sampler from row labels was a bug (indices past the end).
        y_win = np.concatenate([y[SEQ_SIZE - 1:] for y in train_ys])
        cls_count = np.bincount(y_win, minlength=3).astype(np.float64)
        w = 1.0 / np.maximum(cls_count, 1)
        sampler = torch.utils.data.WeightedRandomSampler(
            w[y_win], len(y_win), replacement=True)
        train_dl = DataLoader(train_ds, BATCH, sampler=sampler, **kw)
        print(f"  balanced sampling: window class counts {cls_count.astype(int).tolist()}")
    else:
        train_dl = DataLoader(train_ds, BATCH, shuffle=True, **kw)
    val_dl = DataLoader(LOBDataset(val_x, val_y), BATCH, shuffle=False, **kw)
    test_dl = DataLoader(LOBDataset(test_x, test_y), BATCH, shuffle=False, **kw)

    # ── Sample-size confirmation ──────────────────────────────────────
    print(f"  windows: train={len(train_dl.dataset):,}  "
          f"val={len(val_dl.dataset):,}  test={len(test_dl.dataset):,}")
    for _name, _yy in [("train", np.concatenate(train_ys)),
                       ("val", val_y), ("test", test_y)]:
        _u, _c = np.unique(_yy, return_counts=True)
        _d = dict(zip(_u.tolist(), _c.tolist()))
        print(f"  {_name} labels: down={_d.get(0, 0):,}  "
              f"stat={_d.get(1, 0):,}  up={_d.get(2, 0):,}")
    if args.dry_run:
        print("Dry run: sample sizes confirmed, exiting before training.")
        return

    # ── DeepLOB (paper-code Backbone, rescaled 144 -> 126 features) ──────
    class Backbone(nn.Module):
        """conv1: 126 -> 63; conv2: 63 -> 31; conv3 (1,31): 31 -> 1.
        Temporal (4,1) convs have no padding, so T 100 -> 82 at the LSTM,
        exactly as in the paper code. conv1 LeakyReLU, conv2 Tanh,
        conv3 LeakyReLU; Inception 3 branches x (2*conv) filters."""
        def __init__(self, conv=16):
            super().__init__()
            inc = conv * 2
            self.conv1 = nn.Sequential(
                nn.Conv2d(1, conv, (1, 2), stride=(1, 2)), nn.LeakyReLU(0.01), nn.BatchNorm2d(conv),
                nn.Conv2d(conv, conv, (4, 1)), nn.LeakyReLU(0.01), nn.BatchNorm2d(conv),
                nn.Conv2d(conv, conv, (4, 1)), nn.LeakyReLU(0.01), nn.BatchNorm2d(conv),
            )
            self.conv2 = nn.Sequential(
                nn.Conv2d(conv, conv, (1, 2), stride=(1, 2)), nn.Tanh(), nn.BatchNorm2d(conv),
                nn.Conv2d(conv, conv, (4, 1)), nn.Tanh(), nn.BatchNorm2d(conv),
                nn.Conv2d(conv, conv, (4, 1)), nn.Tanh(), nn.BatchNorm2d(conv),
            )
            self.conv3 = nn.Sequential(
                nn.Conv2d(conv, conv, (1, 31)), nn.LeakyReLU(0.01), nn.BatchNorm2d(conv),
                nn.Conv2d(conv, conv, (4, 1)), nn.LeakyReLU(0.01), nn.BatchNorm2d(conv),
                nn.Conv2d(conv, conv, (4, 1)), nn.LeakyReLU(0.01), nn.BatchNorm2d(conv),
            )
            self.b1 = nn.Sequential(
                nn.Conv2d(conv, inc, (1, 1), padding="same"), nn.LeakyReLU(0.01), nn.BatchNorm2d(inc),
                nn.Conv2d(inc, inc, (3, 1), padding="same"), nn.LeakyReLU(0.01), nn.BatchNorm2d(inc),
            )
            self.b2 = nn.Sequential(
                nn.Conv2d(conv, inc, (1, 1), padding="same"), nn.LeakyReLU(0.01), nn.BatchNorm2d(inc),
                nn.Conv2d(inc, inc, (5, 1), padding="same"), nn.LeakyReLU(0.01), nn.BatchNorm2d(inc),
            )
            self.b3 = nn.Sequential(
                nn.MaxPool2d((3, 1), stride=(1, 1), padding=(1, 0)),
                nn.Conv2d(conv, inc, (1, 1), padding="same"), nn.LeakyReLU(0.01), nn.BatchNorm2d(inc),
            )

        def forward(self, x):
            x = self.conv1(x)
            x = self.conv2(x)
            x = self.conv3(x)
            x = torch.cat([self.b1(x), self.b2(x), self.b3(x)], dim=1)
            return x.squeeze(-1).permute(0, 2, 1)  # (B, 82, 3*inc)

    class DeepLOB(nn.Module):
        def __init__(self, conv=16):
            super().__init__()
            self.backbone = Backbone(conv)
            d = conv * 6  # 3 branches x (2*conv filters): 96 (conv 16) or 192 (conv 32)
            self.lstm = nn.LSTM(d, 64, num_layers=1, batch_first=True)
            self.fc = nn.Linear(64, N_CLASSES)

        def forward(self, x):
            x = self.backbone(x)
            out, _ = self.lstm(x)
            return self.fc(out[:, -1, :])  # logits (no softmax; CrossEntropyLoss)

    # ── Train (paper-code setup) ──────────────────────────────────────────
    def evaluate(model, loader):
        model.eval()
        yp, yt = [], []
        with torch.no_grad():
            for xb, yb in loader:
                yp.append(model(xb.to(DEVICE)).argmax(1).cpu().numpy())
                yt.append(yb.numpy())
        y_true = np.concatenate(yt)
        y_pred = np.concatenate(yp)
        acc = accuracy_score(y_true, y_pred)
        mf1 = f1_score(y_true, y_pred, labels=[0, 1, 2], average="macro", zero_division=0)
        rep = classification_report(y_true, y_pred, labels=[0, 1, 2],
                                    target_names=["down", "stat", "up"], digits=4, zero_division=0)
        return acc, mf1, rep

    model = DeepLOB(args.filters).to(DEVICE)
    opt = torch.optim.Adam(model.parameters(), lr=LR, eps=1e-8, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=MAX_EPOCHS, eta_min=LR * 0.01)
    crit = nn.CrossEntropyLoss()
    best_f = 0.0
    best_st = None
    best_ep = 0
    pat = 0
    history = []

    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"\nDeepLOB-AAPL params: {n_params:,}\nTraining …\n")

    for ep in range(1, MAX_EPOCHS + 1):
        model.train()
        t0 = time.time()
        loss_sum = 0.0
        for xb, yb in train_dl:
            xb, yb = xb.to(DEVICE), yb.to(DEVICE)
            opt.zero_grad()
            loss = crit(model(xb), yb)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            loss_sum += loss.item()
        sched.step()
        v_acc, v_f1, _ = evaluate(model, val_dl)
        cur_lr = opt.param_groups[0]["lr"]
        train_loss = loss_sum / len(train_dl)
        history.append({"epoch": ep, "train_loss": train_loss,
                        "val_acc": v_acc, "val_f1": v_f1, "lr": cur_lr})
        print(f"Ep {ep:3d}  loss={train_loss:.4f}  "
              f"val_acc={v_acc:.4f}  val_f1={v_f1:.4f}  lr={cur_lr:.2e}  ({time.time() - t0:.0f}s)")
        if v_f1 > best_f:
            best_f = v_f1
            best_ep = ep
            best_st = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            torch.save(best_st, best_path)  # save on improvement, not only at end
            print(f"  saved best weights -> {best_path} (val_f1={best_f:.4f})")
            pat = 0
        else:
            pat += 1
            if pat >= PATIENCE:
                print(f"Early stop ep {ep}")
                break

    if best_st is None:  # never improved (should not happen); save current
        best_st = {k: v.cpu().clone() for k, v in model.state_dict().items()}
        torch.save(best_st, best_path)
        best_ep = MAX_EPOCHS
    model.load_state_dict(best_st)
    va, vf, vr = evaluate(model, val_dl)
    ta, tf, tr = evaluate(model, test_dl)
    print(f"\n── Results ──────────────────────────────────────────────────────")
    print(f"Val   acc={va:.4f}  macro-F1={vf:.4f}\n{vr}")
    print(f"Test  acc={ta:.4f}  macro-F1={tf:.4f}\n{tr}")

    result = {
        "model": "DeepLOB-AAPL-126",
        "val_acc": float(va), "val_f1": float(vf),
        "test_acc": float(ta), "test_f1": float(tf),
        "best_epoch": int(best_ep), "best_val_f1": float(best_f),
        "early_stop_metric": "val_f1",
        "n_params": int(n_params),
        "val_report": vr, "test_report": tr,
        "history": history,
        "config": {"data_dir": DATA_DIR, "train_days": TRAIN_DAYS,
                   "split_day": SPLIT_DAY, "val_frac": VAL_FRAC, "embargo": EMBARGO,
                   "seq_size": SEQ_SIZE, "n_feats": N_FEATS, "filters": args.filters,
                   "batch_size": BATCH, "lr": LR, "adam_eps": 1e-8,
                   "weight_decay": 1e-4, "clip": 1.0,
                   "scheduler": "CosineAnnealingLR", "patience": PATIENCE,
                   "max_epochs": MAX_EPOCHS, "seed": SEED,
                   "label": args.label,
                   "theta": float(args.theta) if args.label == "ca10" else 4.5e-05,
                   "label_rule": ("ca10: (mean next 10 mids - mean trailing 10 mids)/past, "
                                  f"theta {args.theta:g}" if args.label == "ca10" else
                                  "ca_4: (mean next 4 mids - mean trailing 4 mids)/past, theta 4.5e-05")},
    }
    with open(out_path, "w") as f:
        json.dump(result, f, indent=2)
    print(f"Wrote {out_path}")
    print(f"Best weights: {best_path}")
    return result


if __name__ == "__main__":
    main()
