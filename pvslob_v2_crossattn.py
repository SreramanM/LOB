"""
pvslob_v2_crossattn.py — PVSLOB Variant 2: CNN StreamEncoder + CrossAttention + LSTM
======================================================================================
Architecture (adds cross-attention between price and volume before LSTM):
  - Three CNN StreamEncoders: price (20), volume (20), derived (104) → (B, T', 64)
  - CrossAttentionFusion: price ↔ volume bidirectional attention (p2v + v2p)
  - Fusion: cat([p_attn, v_attn, d]) → LSTM(192, 128) → FC(128, 3)
  - No BiN, no Transformer, no EMA

Key difference from V1:
  - Cross-attention lets price/volume streams inform each other BEFORE LSTM
  - CrossAttnFusion: p_out = LayerNorm(MHA(q=p, k=v, v=v) + p)
                     v_out = LayerNorm(MHA(q=v, k=p, v=p) + v)

Usage:
  python pvslob_v2_crossattn.py --norm zscore --k-index 4 --seed 42
"""
import argparse, copy, json, os, random, zipfile
from datetime import datetime
import numpy as np, torch, torch.nn as nn
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from torch.utils.data import ConcatDataset, DataLoader, Dataset

parser = argparse.ArgumentParser()
parser.add_argument("--data",       default="BenchmarkDatasets.zip")
parser.add_argument("--norm",       default="Zscore", choices=["Zscore","DecPre"])
parser.add_argument("--out",        default=None)
parser.add_argument("--epochs",     type=int,   default=100)
parser.add_argument("--batch-size", type=int,   default=256)
parser.add_argument("--lr",         type=float, default=5e-4)
parser.add_argument("--patience",   type=int,   default=20)
parser.add_argument("--no-scheduler", action="store_true",
                    help="Disable CosineAnnealingLR (default: scheduler ON, as in deeplob.py)")
parser.add_argument("--k-index",    type=int,   default=4,
                    help="0=k10,1=k20,2=k30,3=k50,4=k100")
parser.add_argument("--seed",       type=int,   default=42)
args = parser.parse_args()

NORM = args.norm
if args.out is None:
    K_NAMES = {0:"k10",1:"k20",2:"k30",3:"k50",4:"k100"}
    args.out = f"pvslob_v2_crossattn_{NORM.lower()}_{K_NAMES[args.k_index]}_s{args.seed}_results.json"

DEVICE    = torch.device("cuda" if torch.cuda.is_available() else "cpu")
SEQ_SIZE  = 100; K_INDEX = args.k_index; N_FEATS = 144; N_CLASSES = 3
EMBARGO   = SEQ_SIZE - 1

PREFIX    = f"BenchmarkDatasets/NoAuction/1.NoAuction_{NORM}/"
NORM_DIR  = "ZScore" if NORM == "Zscore" else NORM
TRAIN_F   = PREFIX + f"NoAuction_{NORM}_Training/Train_Dst_NoAuction_{NORM_DIR}_CF_7.txt"
TEST_FS   = [PREFIX + f"NoAuction_{NORM}_Testing/Test_Dst_NoAuction_{NORM_DIR}_CF_{i}.txt"
             for i in [7, 8, 9]]

PRICE_IDX = list(range(0, 40, 2))
VOL_IDX   = list(range(1, 40, 2))
DERIV_IDX = list(range(40, 144))
CLASS_NAMES = ["Up", "Stationary", "Down"]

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
    tr_dl = DataLoader(LOBDataset(tr), args.batch_size, shuffle=True,  **kw)
    vl_dl = DataLoader(LOBDataset(vl), args.batch_size, shuffle=False, **kw)
    te_dl = DataLoader(ConcatDataset([LOBDataset(t) for t in tests]), args.batch_size, False, **kw)
    print(f"windows: train={len(tr_dl.dataset):,} val={len(vl_dl.dataset):,} test={len(te_dl.dataset):,}")
    return tr_dl, vl_dl, te_dl

# ── Model ─────────────────────────────────────────────────────────────────────
class StreamEncoder(nn.Module):
    """CNN encoder for one feature stream. (B, F, T) → (B, T', 64)"""
    def __init__(self, d=64):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(1, 32, (1,2), stride=(1,2)), nn.LeakyReLU(0.01), nn.BatchNorm2d(32),
            nn.Conv2d(32, 32, (4,1)),               nn.LeakyReLU(0.01), nn.BatchNorm2d(32),
            nn.Conv2d(32, d,  (4,1)),               nn.LeakyReLU(0.01), nn.BatchNorm2d(d),
        )
    def forward(self, x):
        return self.conv(x.unsqueeze(1)).mean(dim=-2).permute(0, 2, 1)

class CrossAttentionFusion(nn.Module):
    """
    Bidirectional cross-attention between price and volume streams.
    price  ← attend to volume (p2v)
    volume ← attend to price  (v2p)
    Each with residual + LayerNorm.
    """
    def __init__(self, dim, num_heads=4):
        super().__init__()
        self.p2v = nn.MultiheadAttention(dim, num_heads, batch_first=True)
        self.v2p = nn.MultiheadAttention(dim, num_heads, batch_first=True)
        self.norm_p = nn.LayerNorm(dim)
        self.norm_v = nn.LayerNorm(dim)
    def forward(self, p, v):  # p, v: (B, T', 64)
        p_out, _ = self.p2v(query=p, key=v, value=v, need_weights=False)
        v_out, _ = self.v2p(query=v, key=p, value=p, need_weights=False)
        return self.norm_p(p_out + p), self.norm_v(v_out + v)

class PVSLOBCrossAttn(nn.Module):
    """
    V2: CNN StreamEncoders + CrossAttentionFusion(price↔volume) + LSTM.
    After cross-attention: cat([p, v, d]) → LSTM(192, 128) → FC(128, 3)
    """
    def __init__(self):
        super().__init__()
        self.pe = StreamEncoder(64)
        self.ve = StreamEncoder(64)
        self.de = StreamEncoder(64)
        self.cross_attn = CrossAttentionFusion(64, num_heads=4)
        self.lstm = nn.LSTM(192, 128, num_layers=1, batch_first=True)
        self.fc   = nn.Linear(128, N_CLASSES)

        self.register_buffer('pi', torch.tensor(PRICE_IDX))
        self.register_buffer('vi', torch.tensor(VOL_IDX))
        self.register_buffer('di', torch.tensor(DERIV_IDX))

    def forward(self, x):  # x: (B, T, 144)
        xT = x.permute(0, 2, 1)
        p  = self.pe(xT[:, self.pi, :])               # (B, T', 64)
        v  = self.ve(xT[:, self.vi, :])               # (B, T', 64)
        d  = self.de(xT[:, self.di, :])               # (B, T', 64)
        p, v = self.cross_attn(p, v)                  # bidirectional cross-attn
        fused = torch.cat([p, v, d], dim=-1)           # (B, T', 192)
        out, _ = self.lstm(fused)
        return self.fc(out[:, -1, :])

# ── Training ──────────────────────────────────────────────────────────────────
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
                target_names=CLASS_NAMES, digits=4, output_dict=True, zero_division=0),
            "confusion_matrix": confusion_matrix(targets, preds, labels=[0,1,2]).tolist()}

def save_plots(history, test_metrics, prefix):
    eps = [h["epoch"] for h in history]
    plt.figure(figsize=(10,4))
    plt.subplot(1,2,1)
    plt.plot(eps, [h["train_loss"] for h in history], label="Train loss")
    plt.plot(eps, [h["val_loss"]   for h in history], label="Val loss")
    plt.xlabel("Epoch"); plt.ylabel("Loss"); plt.title("Loss"); plt.legend(); plt.grid(True)
    plt.subplot(1,2,2)
    plt.plot(eps, [h["val_f1"] for h in history], label="Val macro-F1", color="orange")
    plt.xlabel("Epoch"); plt.ylabel("Macro F1"); plt.title("Val F1"); plt.legend(); plt.grid(True)
    plt.tight_layout(); plt.savefig(prefix + "_loss.png", dpi=150); plt.close()
    f1s = [test_metrics["report"][c]["f1-score"] for c in CLASS_NAMES]
    bars = plt.bar(CLASS_NAMES, f1s, color=["#2ecc71","#3498db","#e74c3c"])
    for b, v in zip(bars, f1s): plt.text(b.get_x()+b.get_width()/2, v+0.005, f"{v:.3f}", ha="center")
    plt.ylim(0,1.05); plt.ylabel("F1"); plt.title("Per-class F1"); plt.grid(axis="y")
    plt.tight_layout(); plt.savefig(prefix + "_f1.png", dpi=150); plt.close()

def train(model, tr_dl, vl_dl, te_dl):
    crit = nn.CrossEntropyLoss()
    opt  = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = None if args.no_scheduler else torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs, eta_min=args.lr * 0.01)
    best_f1, best_state, best_ep, history = -1.0, None, -1, []
    prefix = args.out.replace(".json","")
    print(f"\n{'='*65}\nV2 CrossAttn | {NORM} | k_index={K_INDEX} | lr={args.lr}")
    print(f"Params: {sum(p.numel() for p in model.parameters()):,}\n{'='*65}")
    patience_ctr = 0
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
            best_f1 = vm["macro_f1"]; best_ep = ep
            best_state = copy.deepcopy(model.state_dict())
            torch.save(best_state, prefix + "_best.pt")
            patience_ctr = 0
        else:
            patience_ctr += 1
        history.append({"epoch":ep,"train_loss":tl/tn,"train_acc":tc/tn,
                         "val_loss":vm["loss"],"val_acc":vm["accuracy"],"val_f1":vm["macro_f1"]})
        print(f"Ep {ep:03d} | loss={tl/tn:.4f} acc={tc/tn:.4f} | val_acc={vm['accuracy']:.4f} "
              f"val_f1={vm['macro_f1']:.4f} {'*' if is_best else f'(p={patience_ctr})'} | {datetime.now()-t0}", flush=True)
        if patience_ctr >= args.patience:
            print(f"Early stop at epoch {ep}"); break
    model.load_state_dict(best_state)
    tm = evaluate(model, te_dl, crit)
    print(f"\nBEST ep={best_ep} val_f1={best_f1:.4f} | TEST acc={tm['accuracy']:.4f} F1={tm['macro_f1']:.4f}")
    return history, best_ep, best_f1, tm

def main():
    set_seed(args.seed)
    tr, vl, tests = load_data()
    tr_dl, vl_dl, te_dl = make_loaders(tr, vl, tests)
    model = PVSLOBCrossAttn().to(DEVICE)
    history, best_ep, best_f1, tm = train(model, tr_dl, vl_dl, te_dl)
    prefix = args.out.replace(".json","")
    results = {"model":"PVSLOBCrossAttn","variant":"v2_crossattn","norm":NORM,"k_index":K_INDEX,
               "protocol":"CF_7 train/val, Test CF_7+CF_8+CF_9 (3-day)",
               "hyperparams":{"epochs":args.epochs,"batch_size":args.batch_size,"lr":args.lr,
                              "scheduler":"none" if args.no_scheduler else "CosineAnnealingLR",
                              "patience":args.patience,"seq_size":SEQ_SIZE,"seed":args.seed},
               "best_epoch":best_ep,"best_val_f1":best_f1,"test":tm,"history":history}
    with open(args.out,"w") as f: json.dump(results, f, indent=2)
    save_plots(history, tm, prefix)
    print(f"\nSaved → {args.out}  |  macro-F1={tm['macro_f1']:.4f}")

if __name__ == "__main__": main()
