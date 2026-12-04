"""
pvslob.py — PVSLOB on FI-2010 NoAuction ZScore (CF_7 only)
==========================================================
One code for both fusions. Uses all 144 features in both fusions.
  * Three streams, identical in both fusions:
      price   — cols 0,2,...,38  (ask_p1, bid_p1, ask_p2, bid_p2, ...)
      volume  — cols 1,3,...,39  (ask_v1, bid_v1, ask_v2, bid_v2, ...)
      derived — cols 40:144      (104 derived features, same StreamEncoder)
    Each stream is a StreamEncoder(64) -> (B, T'=94, 64). The derived encoder
    reuses the same conv stack as price/volume, for consistency with the
    DeepLOB backbone (which also convs over all 144). No claim is made that
    the (1,2) pairing over derived features is semantic — it is learned
    local mixing, exactly as in DeepLOB.
  * Fusion (both models, LSTM input 320 = 5 x 64):
      concat:    [p, v, d, p-v, p*v]  -> LSTM(320,128) -> FC(128,3)
      crossattn: [po, vo, d, po-vo, po*vo] -> LSTM(320,128) -> FC(128,3)
    The derived stream d is IDENTICAL in both fusions, so the ablation
    isolates concat vs cross-attention.
  * Price/volume layout: FI-2010 layout is col0=ask_p1, col1=ask_v1,
    col2=bid_p1, col3=bid_v1, ... The first (1,2) stride-2 conv therefore
    pairs ask/bid at the SAME level (the spread pair), not ask_i with ask_{i+1}.
  * Embargo 100: every train label's future (sp-1+k, k<=100) stays strictly
    before the first val feature. Uniform for all horizons.
  * Adam with weight_decay=1e-4. CrossAttnBlock dropout is 0.0, so concat
    and crossattn differ ONLY in fusion, not in regularisation.
  * Seed-identical shared modules: in both classes the shared modules
    (pe, ve, de, lstm, fc) are constructed first, in that order, and the
    fusion-specific CrossAttnBlocks only after them in the crossattn
    class. So under the same seed the shared weights start identical;
    only the cross-attention weights are extra.
  * Seed-identical data order: the train loader uses its own
    torch.Generator seeded with args.seed, so the shuffle order does
    not depend on how much RNG the model construction consumed. The
    two fusions therefore see the same batches in the same order.
  * Labels: FI-2010 raw labels are 1=Up, 2=Stationary, 3=Down, so after
    -1 the classes are 0=Up, 1=Stationary, 2=Down. Per-class names in
    the report / plots follow that order, not Down first.
  * Test loader uses shuffle=False. p-v / p*v are interaction features
    only — no claim they model price-volume relations.
    Loss is unweighted CE; macro-F1 is the metric.
    Report the 18-run mean +/- std over seeds, not seed-42 values.
  * NOT like-for-like vs the other three models (disclose in the paper):
    PVSLOB: LR 5e-4, CosineAnnealingLR (same as the other codes),
    patience 20, drop_last No, dropout 0, LSTM
    seq 94, hidden 128. DeepLOB: LR 1e-2, cosine, patience 10, seq 82,
    hidden 64. SAL: LR 3e-3, cosine, patience 10, dropout 0.1 before
    FC, seq 82, hidden 64. VGLOB: LR 1e-2, cosine, patience 100,
    drop_last Yes (train only), seq 82, hidden 64. DeepLOB and SAL
    stop early after ~10 epochs; VGLOB and PVSLOB run all 100 epochs
    and keep the best val epoch, which gives the second group ~100
    chances at a lucky val F1 on one 20% slice. Two DeepLOB control
    rows, both at LR 5e-4 / patience 100: (1) matched recipe, scheduler
    ON (cosine, like PVSLOB) — tests the recipe; (2) no-scheduler
    (--no-scheduler) — isolates the scheduler. If PVSLOB's gain over
    DeepLOB disappears on row (1), the gain is recipe, not architecture.
    Row (2) is NOT the matched control, even though it was called the
    "PVSLOB recipe" before PVSLOB added cosine.
  * Limitation: StreamEncoder mean-pools over the feature axis, so
    after it the model cannot tell level 1 from level 10. DeepLOB
    keeps level information with its (1,36) conv. This is a real
    architectural handicap for PVSLOB's price/volume streams.
  * Test files: CF_8 and CF_9 are single-day files (days 9 and 10),
    not cumulative, so they do not overlap each other; Test CF_7 is
    day 8 and is excluded from this 2-day test.

One code for both fusions, across horizons and seeds:
    1) concat     — 3x StreamEncoder + concat [p, v, d, p-v, p*v]
                    + LSTM(320,128) — 268,995 params (verified)
    2) crossattn  — 3x StreamEncoder + CrossAttnBlock (p2v + v2p)
                    + [po, vo, d, po-vo, po*vo] + LSTM(320,128)
                    — 335,939 params (verified), LR 5e-4
Protocol : Train CF_7 (80%) | Val CF_7 (20%, embargo=100)
           Test CF_8+CF_9 — 2-DAY test (days 9-10; day 8 = Test CF_7 is
           NOT included). Non-standard vs published 3-day Setup 2;
           do NOT compare head-to-head with published 3-day numbers.
Features : 144 (40 raw + 104 derived, all used)
LR       : 5e-4 for BOTH fusions, + CosineAnnealingLR (same as the
           other codes: T_max=100 epochs, eta_min=LR*0.01)
Training : Adam (wd=1e-4), CosineAnnealingLR, patience 20 (early stopping,
           no early stopping over 100 epochs), 100 epochs,
           best checkpoint by val Macro-F1. --no-scheduler disables the
           scheduler, restoring the previous no-scheduler setting.
Run matrix: --fusion concat|crossattn x --k-index 0|3|4 (k=10/50/100)
            x --seed 42|1|2  =  18 runs
"""
import argparse, copy, json, os, random, zipfile
from datetime import datetime
import numpy as np, torch, torch.nn as nn

import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from torch.utils.data import ConcatDataset, DataLoader, Dataset

parser = argparse.ArgumentParser()
parser.add_argument("--data",       default="BenchmarkDatasets.zip")
parser.add_argument("--out",        default="pvslob_zscore_results.json")
parser.add_argument("--epochs",     type=int,   default=100)
parser.add_argument("--batch-size", type=int,   default=64)
parser.add_argument("--lr",         type=float, default=5e-4)
parser.add_argument("--seed",       type=int,   default=42)
parser.add_argument("--k-index",    type=int,   default=4)
parser.add_argument("--fusion",     default="concat", choices=["concat", "crossattn"])
parser.add_argument("--variant",    default="", help="Tag recorded in the results JSON and used by the runner in the output filename")
parser.add_argument("--patience",   type=int,   default=20, help="Early stopping: stop after this many epochs with no val macro-F1 improvement")
parser.add_argument("--no-scheduler", action="store_true",
                    help="Disable CosineAnnealingLR, restoring the previous no-scheduler setting")
args = parser.parse_args()

DEVICE   = torch.device("cuda" if torch.cuda.is_available() else "cpu")
SEQ_SIZE = 100; K_INDEX = args.k_index; N_FEATS = 144; N_CLASSES = 3
K_RAW    = {0: 10, 1: 20, 2: 30, 3: 50, 4: 100}  # raw events per K_INDEX
# EMBARGO=100 (not 99): train last label at sp-1 looks to sp-1+K_RAW[K_INDEX], which
# must stay < first val feature at sp+EMBARGO for K_RAW<=100. See header.
EMBARGO  = SEQ_SIZE
NORM     = "ZScore"
PREFIX   = "BenchmarkDatasets/NoAuction/1.NoAuction_Zscore/"
TRAIN_F  = PREFIX + "NoAuction_Zscore_Training/Train_Dst_NoAuction_ZScore_CF_7.txt"
TEST_FS  = [PREFIX + f"NoAuction_Zscore_Testing/Test_Dst_NoAuction_ZScore_CF_{i}.txt" for i in [8, 9]]

def set_seed(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(s)
    torch.backends.cudnn.deterministic = True; torch.backends.cudnn.benchmark = False
set_seed(args.seed)

def load_zip(member):
    with zipfile.ZipFile(args.data) as zf:
        with zf.open(member) as f: return np.loadtxt(f).astype(np.float32)

def load_data():
    cf7   = load_zip(TRAIN_F)
    sp    = int(0.8 * cf7.shape[1])
    train = cf7[:, :sp]; val = cf7[:, sp + EMBARGO:]
    tests = [load_zip(f) for f in TEST_FS]
    print(f"train={train.shape[1]} val={val.shape[1]} test={[t.shape[1] for t in tests]}")
    return train, val, tests

class LOBDataset(Dataset):
    def __init__(self, data):
        x = data[:N_FEATS].T.astype(np.float32)
        y = (data[-5:].T[:, K_INDEX] - 1).astype(np.int64)
        assert y.min() >= 0 and y.max() < N_CLASSES
        self.x = torch.from_numpy(x); self.y = torch.from_numpy(y)
        self._n = len(self.x) - SEQ_SIZE + 1
    def __len__(self): return self._n
    def __getitem__(self, i):
        return self.x[i:i+SEQ_SIZE], self.y[i+SEQ_SIZE-1]

def make_loaders(tr, vl, tests):
    nw = min(4, os.cpu_count() or 1)
    kw = dict(num_workers=nw, pin_memory=torch.cuda.is_available(), persistent_workers=(nw>0))
    # Train loader gets its own generator, seeded with args.seed, so the
    # shuffle order is identical across fusions regardless of how much
    # RNG model construction consumed (the cross-attn blocks draw extra
    # random numbers when built). Val/test are shuffle=False, unaffected.
    g = torch.Generator().manual_seed(args.seed)
    tr_dl = DataLoader(LOBDataset(tr),  args.batch_size, shuffle=True, generator=g, **kw)
    vl_dl = DataLoader(LOBDataset(vl),  args.batch_size, shuffle=False, **kw)
    te_dl = DataLoader(ConcatDataset([LOBDataset(t) for t in tests]), args.batch_size, shuffle=False, **kw)
    print(f"windows: train={len(tr_dl.dataset):,} val={len(vl_dl.dataset):,} test={len(te_dl.dataset):,}")
    return tr_dl, vl_dl, te_dl

# ── Model ─────────────────────────────────────────────────────────────────────
class StreamEncoder(nn.Module):
    """
    CNN encoder for a single price or volume stream.
    Input: (B, 1, T, 20) — 10 ask + 10 bid values over T timesteps
    (ask_p1, bid_p1, ask_p2, bid_p2, ... for price; same for volume).
    The first (1,2) stride-2 conv pairs ask/bid at the same level.
    Output: (B, T', d) after Conv2d reduction + mean pooling over feature dim.
    T' = 94 (the two (4,1) convs have no padding: 100 -> 97 -> 94).
    """
    def __init__(self, d=64):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(1, 32, (1,2), stride=(1,2)), nn.LeakyReLU(0.01), nn.BatchNorm2d(32),
            nn.Conv2d(32, 32, (4,1)),              nn.LeakyReLU(0.01), nn.BatchNorm2d(32),
            nn.Conv2d(32, d,  (4,1)),              nn.LeakyReLU(0.01), nn.BatchNorm2d(d),
        )
    def forward(self, x):
        return self.conv(x).mean(dim=-1).permute(0, 2, 1)  # (B, T', d)

class CrossAttnBlock(nn.Module):
    """Cross-attention: query attends to key/value context.
    Dropout is 0.0 by design (fixed Dec 3): the concat fusion has no dropout,
    so any dropout here would confound the fusion ablation with regularisation.
    """
    def __init__(self, d=64, heads=4):
        super().__init__()
        self.attn  = nn.MultiheadAttention(d, heads, dropout=0.0, batch_first=True)
        self.norm1 = nn.LayerNorm(d)
        self.ffn   = nn.Sequential(nn.Linear(d, d*2), nn.ReLU(), nn.Dropout(0.0), nn.Linear(d*2, d))
        self.norm2 = nn.LayerNorm(d)
        self.drop  = nn.Dropout(0.0)
    def forward(self, q, k, v):
        a, _ = self.attn(q, k, v)
        x = self.norm1(q + self.drop(a))
        return self.norm2(x + self.drop(self.ffn(x)))

class PVSLOBConcat(nn.Module):
    """
    Price-Volume separated LOB model, concat fusion (NO cross-attention):
    - StreamEncoder for price (ask_p1, bid_p1, ask_p2, bid_p2, ...),
      volume (ask_v1, bid_v1, ...) and derived (cols 40:144, 104 features)
    - Fusion by concatenation: [p, v, d, p-v, p*v] -> LSTM(320,128) -> FC(128,3)
      p-v / p*v are interaction features only, not a model of price-volume
      relations. Derived stream d is identical in the crossattn model.
    268,995 params.
    """
    def __init__(self):
        super().__init__()
        # Shared modules first, in this order — same order as PVSLOB, so
        # under the same seed they start from identical weights.
        self.pe    = StreamEncoder(64); self.ve = StreamEncoder(64)
        self.de    = StreamEncoder(64)  # derived stream, cols 40:144
        self.lstm  = nn.LSTM(320, 128, num_layers=1, batch_first=True)
        self.fc    = nn.Linear(128, N_CLASSES)

    def forward(self, x):  # x: (B, T, 144)
        # Price (even indices) / volume (odd indices) from the 40 raw LOB cols
        p = self.pe(x[:, :, 0:40:2].unsqueeze(1))  # (B, T', 64)  — price stream
        v = self.ve(x[:, :, 1:40:2].unsqueeze(1))  # (B, T', 64)  — volume stream
        d = self.de(x[:, :, 40:144].unsqueeze(1))  # (B, T', 64)  — derived stream
        cat = torch.cat([p, v, d, p - v, p * v], dim=-1)  # (B, T', 320) — concat, no attention
        out, _ = self.lstm(cat)
        return self.fc(out[:, -1, :])

class PVSLOB(nn.Module):
    """
    Price-Volume separated LOB model, cross-attention fusion:
    - StreamEncoder for price (ask/bid interleaved, first 40 cols), volume,
      and derived (cols 40:144, 104 features)
    - Bidirectional cross-attention: price-queries-volume and volume-queries-price
    - Fusion [po, vo, d, po-vo, po*vo] → LSTM(320,128) → FC(128,3)
      p-v / p*v are interaction features only, as in the concat model.
      Derived stream d is identical to the concat model.
    335,939 params.
    """
    def __init__(self):
        super().__init__()
        # Shared modules first, in the same order as PVSLOBConcat, so
        # under the same seed they start from identical weights.
        # Fusion-specific CrossAttnBlocks are built AFTER them — building
        # them first would shift the RNG stream and give the LSTM/FC
        # different starting weights in the two fusions.
        self.pe  = StreamEncoder(64); self.ve = StreamEncoder(64)
        self.de  = StreamEncoder(64)  # derived stream, cols 40:144
        self.lstm = nn.LSTM(320, 128, num_layers=1, batch_first=True)
        self.fc   = nn.Linear(128, N_CLASSES)
        self.p2v = CrossAttnBlock(64); self.v2p = CrossAttnBlock(64)

    def forward(self, x):  # x: (B, T, 144)
        # Price (even indices) / volume (odd indices) from the 40 raw LOB cols
        p = self.pe(x[:, :, 0:40:2].unsqueeze(1))  # (B, T', 64)  — price stream
        v = self.ve(x[:, :, 1:40:2].unsqueeze(1))  # (B, T', 64)  — volume stream
        d = self.de(x[:, :, 40:144].unsqueeze(1))  # (B, T', 64)  — derived stream
        po = self.p2v(p, v, v)                       # price queries volume context
        vo = self.v2p(v, p, p)                       # volume queries price context
        cat = torch.cat([po, vo, d, po-vo, po*vo], dim=-1)  # (B, T', 320)
        out, _ = self.lstm(cat)  # LSTM zero states are the default
        return self.fc(out[:, -1, :])

def evaluate(model, loader, criterion):
    model.eval(); losses, preds, targets = [], [], []
    with torch.no_grad():
        for x, y in loader:
            x, y = x.to(DEVICE), y.to(DEVICE)
            logits = model(x); losses.append(criterion(logits, y).item())
            preds.extend(logits.argmax(1).cpu().tolist()); targets.extend(y.cpu().tolist())
    return {"loss": float(np.mean(losses)),
            "accuracy": float(accuracy_score(targets, preds)),
            "macro_f1": float(f1_score(targets, preds, average="macro", zero_division=0)),
            "report": classification_report(targets, preds, labels=[0,1,2],
                target_names=["Up","Stationary","Down"], digits=4, output_dict=True, zero_division=0),
            "confusion_matrix": confusion_matrix(targets, preds, labels=[0,1,2]).tolist()}

def save_plots(history, test_metrics, prefix, model_name):
    eps = [h["epoch"] for h in history]
    plt.figure(figsize=(10,4))
    plt.subplot(1,2,1)
    plt.plot(eps, [h["train_loss"] for h in history], label="Train loss")
    plt.plot(eps, [h["val_loss"]   for h in history], label="Val loss")
    plt.xlabel("Epoch"); plt.ylabel("Loss"); plt.title("Loss curve"); plt.legend(); plt.grid(True)
    plt.subplot(1,2,2)
    plt.plot(eps, [h["val_f1"] for h in history], label="Val macro-F1", color="orange")
    plt.xlabel("Epoch"); plt.ylabel("Macro F1"); plt.title("Val F1"); plt.legend(); plt.grid(True)
    plt.tight_layout(); plt.savefig(prefix + "_loss_curve.png", dpi=150); plt.close()
    rep = test_metrics["report"]; classes = ["Up","Stationary","Down"]
    f1s = [rep[c]["f1-score"] for c in classes]
    plt.figure(figsize=(6,4)); bars = plt.bar(classes, f1s, color=["#2ecc71","#3498db","#e74c3c"])
    for b, v in zip(bars, f1s): plt.text(b.get_x()+b.get_width()/2, v+0.005, f"{v:.3f}", ha="center", fontsize=10)
    plt.ylim(0,1.05); plt.ylabel("F1"); plt.title(f"Per-class F1 ({NORM} {model_name})"); plt.grid(axis="y")
    plt.tight_layout(); plt.savefig(prefix + "_f1_bar.png", dpi=150); plt.close()
    cm = np.array(test_metrics["confusion_matrix"])
    plt.figure(figsize=(5,4)); plt.imshow(cm, cmap="Blues"); plt.colorbar()
    for i in range(3):
        for j in range(3): plt.text(j, i, str(cm[i,j]), ha="center", va="center", fontsize=11)
    plt.xticks([0,1,2], classes); plt.yticks([0,1,2], classes)
    plt.xlabel("Predicted"); plt.ylabel("True"); plt.title("Confusion Matrix")
    plt.tight_layout(); plt.savefig(prefix + "_confusion.png", dpi=150); plt.close()

def train(model, tr_dl, vl_dl, te_dl, model_name):
    crit = nn.CrossEntropyLoss()  # unweighted; macro-F1 is the reported metric
    # Adam with L2 weight_decay=1e-4 — NOT plain Adam (see header)
    opt  = torch.optim.Adam(model.parameters(), lr=args.lr, eps=1e-8, weight_decay=1e-4)
    # Same scheduler as DeepLOB / VGLOB / SAL: CosineAnnealingLR,
    # T_max=epochs, eta_min=LR*0.01. --no-scheduler disables it.
    sched = None if args.no_scheduler else torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs, eta_min=args.lr * 0.01)

    best_f1, best_state, best_ep, history = -1.0, None, -1, []
    prefix = args.out.replace(".json", "")
    epochs_no_improve = 0
    print(f"\n{'='*65}\n{model_name} | {NORM} | K_INDEX={K_INDEX} (k={K_RAW[K_INDEX]}) | fusion={args.fusion} | lr={args.lr} | N_FEATS={N_FEATS}")
    print(f"Params: {sum(p.numel() for p in model.parameters()):,}\n{'='*65}")
    for ep in range(1, args.epochs+1):
        t0 = datetime.now(); model.train(); tl = tc = tn = 0
        for x, y in tr_dl:
            x, y = x.to(DEVICE), y.to(DEVICE)
            opt.zero_grad(set_to_none=True); logits = model(x); loss = crit(logits, y)
            loss.backward(); nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
            bs = y.size(0); tl += loss.item()*bs; tn += bs; tc += (logits.argmax(1)==y).sum().item()
        if sched is not None: sched.step()

        vm = evaluate(model, vl_dl, crit)
        is_best = vm["macro_f1"] > best_f1
        if is_best:
            best_f1 = vm["macro_f1"]; best_ep = ep; best_state = copy.deepcopy(model.state_dict())
            # Save best weights immediately so a later timeout cannot lose them
            torch.save(best_state, prefix + "_best.pt")
            epochs_no_improve = 0
        else:
            epochs_no_improve += 1
        _lr = args.lr if sched is None else sched.get_last_lr()[0]
        history.append({"epoch":ep,"train_loss":tl/tn,"train_acc":tc/tn,
                         "val_loss":vm["loss"],"val_acc":vm["accuracy"],"val_f1":vm["macro_f1"],"lr":_lr})
        print(f"Ep {ep:03d} | loss={tl/tn:.4f} acc={tc/tn:.4f} | val_acc={vm['accuracy']:.4f} "
              f"val_f1={vm['macro_f1']:.4f} lr={_lr:.2e} {'*' if is_best else ''} | {datetime.now()-t0}", flush=True)
        if epochs_no_improve >= args.patience:
            print(f"Early stopping at ep {ep}: no val F1 improvement for {args.patience} epochs (best ep {best_ep}, val F1={best_f1:.4f})", flush=True)
            break
    model.load_state_dict(best_state)
    tm = evaluate(model, te_dl, crit)
    print(f"\nBEST ep={best_ep} val_f1={best_f1:.4f} | TEST acc={tm['accuracy']:.4f} F1={tm['macro_f1']:.4f}")
    return history, best_ep, best_f1, tm, best_state

def main():
    set_seed(args.seed)
    tr, vl, tests = load_data()
    tr_dl, vl_dl, te_dl = make_loaders(tr, vl, tests)
    if args.fusion == "concat":
        model, model_name = PVSLOBConcat().to(DEVICE), "PVSLOBConcat"
    else:
        model, model_name = PVSLOB().to(DEVICE), "PVSLOB"
    history, best_ep, best_f1, tm, best_state = train(model, tr_dl, vl_dl, te_dl, model_name)
    prefix = args.out.replace(".json","")
    results = {"model":model_name,"norm":NORM,"k_index":K_INDEX,"k_raw":K_RAW[K_INDEX],
               "fusion":args.fusion,"variant":args.variant,"n_feats":N_FEATS,"n_params":sum(p.numel() for p in model.parameters()),
               "protocol":"CF_7 train/val (embargo=100), Test CF_8+CF_9 (2-day, days 9-10; day 8 excluded)",
               "note":"PVSLOB-CNN, 144 features: 40 raw (price/volume ask/bid interleaved) + 104 derived via a third StreamEncoder, identical in both fusions.",
               "hyperparams":{"epochs":args.epochs,"batch_size":args.batch_size,
                              "lr":args.lr,"seq_size":SEQ_SIZE,"seed":args.seed,"embargo":EMBARGO,
                              "scheduler":"none" if args.no_scheduler else "CosineAnnealingLR","patience":args.patience,"early_stopping":args.patience < args.epochs},
               "best_epoch":best_ep,"best_val_f1":best_f1,"test":tm,"history":history}
    with open(args.out,"w") as f: json.dump(results, f, indent=2)
    torch.save(best_state, prefix + "_best.pt")
    save_plots(history, tm, prefix, model_name)
    print(f"\nSaved → {args.out}  |  {prefix}_best.pt  |  acc={tm['accuracy']:.4f}  macro-F1={tm['macro_f1']:.4f}")

if __name__ == "__main__": main()
