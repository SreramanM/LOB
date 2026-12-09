"""
qcc_cf1_pilot.py — QCC-8 SupCon pilot on FI-2010 CF_1 (Day 1 only)
==================================================================
NEXT ROUND ONLY — do not run while the Final4 45-run matrix is still
going (same GPU box, GPU 6). Run after it completes.

Idea (user, Dec 4, 2026): SupCon on a 4-qubit quantum circuit in finance,
demonstrated on toy LOB data. This pilot tests it on one day, CF_1 ZScore,
before any full 7-day version.

Data    : BenchmarkDatasets.zip, Train CF_1 ZScore only.
          File layout is (features+labels, events): 144 feature rows +
          5 label rows, 39,512 events (Day 1 only). Labels are the
          precomputed FI-2010 labels, last 5 rows, k-index 0..4 =
          10/20/30/50/100 raw events. After -1: 0=Up, 1=Stationary, 2=Down.
Features: 8, top two LOB levels, columns 0..7 of the 144:
          ask_p1, ask_v1, bid_p1, bid_v1, ask_p2, ask_v2, bid_p2, bid_v2
          (same 8 features as QCC-8). ZScore values are clipped to
          [-3, 3] and scaled to [-pi/2, pi/2] for the ZZ angle map.
Split   : chronological 80/20 within CF_1, embargo 100 events between
          train and test. Train ~31,610 rows, test ~7,902 rows
          (exact counts are printed and recorded in the JSON).
          Single snapshot per row (no 100-event window), label = y[t].
Circuit : 4 qubits, PennyLane. Embedding is Four_QuantumEmbedding2
          from qDNA-yonsei/Neural-Quantum-Embedding (embedding.py):
          input[0:4] as single-qubit Z, input[4:8] as pairwise ZZ1,
          N_layers=3, same input each layer. Readout is QCNN_four
          (SU4 blocks, 15 params each, param1 shared in layer 1,
          param2 in layer 2) from the same file: 30 trainable params.
          Embedding output is the 4-dim vector of Pauli-Z expectations.
Training: supervised contrastive (SupCon, temperature 0.07) on the
          normalised 4-dim embeddings, optimised by SPSA (the QCC-8
          optimiser). Pilot scale only: --n-train 2000, --steps 200,
          --batch-size 64. The full QCC-8 used 5,700 SPSA steps at
          batch 256 — this pilot is a fast debug / signal check, not
          a reproduction of that run.
Measure : LINEAR PROBE, not the CatBoost delta. Freeze the embeddings,
          train a logistic regression on train embeddings, report
          test accuracy + macro-F1, for trained AND untrained (random)
          params, plus the majority-class baseline. If SupCon works,
          the trained probe should beat the untrained probe; the
          CatBoost delta (+0.00043 in QCC-8) is too small to judge by.

Requirements on the box: the LOB venv may not have PennyLane.
Check first:  python3 -c "import pennylane; print(pennylane.__version__)"
If missing:   pip install pennylane scikit-learn
(then re-run; do not install into the LOB venv without checking
with the user — PennyLane + torch versions can clash.)

Usage (on the box, after the Final4 run finishes):
  tmux new -s qcc-cf1 -d 'bash run_qcc_cf1_pilot.sh'
"""
import argparse, json, zipfile
from datetime import datetime

import numpy as np

parser = argparse.ArgumentParser()
parser.add_argument("--data", default="BenchmarkDatasets.zip")
parser.add_argument("--out", default="qcc_cf1_pilot_k100_seed42.json")
parser.add_argument("--k-index", type=int, default=4, choices=[0, 1, 2, 3, 4],
                    help="Horizon: 0=10, 1=20, 2=30, 3=50, 4=100 raw events")
parser.add_argument("--train-frac", type=float, default=0.8)
parser.add_argument("--embargo", type=int, default=100)
parser.add_argument("--n-train", type=int, default=2000, help="Train snapshots used for SupCon (subsampled)")
parser.add_argument("--n-test", type=int, default=2000, help="Test snapshots used for the probe (subsampled)")
parser.add_argument("--steps", type=int, default=200, help="SPSA steps (pilot scale; full QCC-8 used 5700)")
parser.add_argument("--batch-size", type=int, default=64)
parser.add_argument("--spsa-lr", type=float, default=0.05)
parser.add_argument("--spsa-eps", type=float, default=0.1)
parser.add_argument("--temp", type=float, default=0.07, help="SupCon temperature")
parser.add_argument("--seed", type=int, default=42)
args = parser.parse_args()

K_RAW = {0: 10, 1: 20, 2: 30, 3: 50, 4: 100}
PREFIX = "BenchmarkDatasets/NoAuction/1.NoAuction_Zscore/"
TRAIN_F = PREFIX + "NoAuction_Zscore_Training/Train_Dst_NoAuction_ZScore_CF_1.txt"
FEAT_COLS = list(range(8))  # top two levels: ask/bid price+volume, levels 1-2


def load_cf1():
    with zipfile.ZipFile(args.data) as zf:
        with zf.open(TRAIN_F) as f:
            data = np.loadtxt(f).astype(np.float32)
    print(f"CF_1 shape (rows, events): {data.shape}")
    assert data.shape[0] == 149, f"expected 144 features + 5 label rows, got {data.shape[0]}"
    x = data[:144].T[:, FEAT_COLS].astype(np.float64)          # (events, 8)
    y = (data[-5:].T[:, args.k_index] - 1).astype(np.int64)    # 0=Up, 1=Stationary, 2=Down
    assert y.min() >= 0 and y.max() < 3
    return x, y


def supcon_loss(emb, labels, temp):
    # emb: (B, 4) already L2-normalised; standard SupCon (Khosla et al.)
    sim = emb @ emb.T / temp
    np.fill_diagonal(sim, -1e9)
    same = (labels[:, None] == labels[None, :])
    same[np.eye(len(labels), dtype=bool)] = False
    # log-softmax over all other samples in the batch
    m = sim.max(axis=1, keepdims=True)
    log_prob = sim - (m + np.log(np.exp(sim - m).sum(axis=1, keepdims=True)))
    n_pos = same.sum(axis=1)
    valid = n_pos > 0
    if not valid.any():
        return 0.0
    loss = -(log_prob * same).sum(axis=1) / np.maximum(n_pos, 1)
    return float(loss[valid].mean())


def main():
    rng = np.random.default_rng(args.seed)
    x, y = load_cf1()
    n = len(x)
    sp = int(args.train_frac * n)
    tr_idx = np.arange(0, sp)
    te_idx = np.arange(sp + args.embargo, n)
    print(f"train rows 0..{sp - 1} ({len(tr_idx)}), embargo {args.embargo}, "
          f"test rows {sp + args.embargo}..{n - 1} ({len(te_idx)})")
    # Scale ZScore features into angles for the ZZ map
    x = np.clip(x, -3.0, 3.0) * (np.pi / 6.0)

    try:
        import pennylane as qml
        from pennylane import numpy as pnp
    except ImportError as e:
        raise SystemExit(
            "PennyLane is not installed in this environment. "
            "Run: pip install pennylane scikit-learn  (then re-run this script). "
            f"Original error: {e}")
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import accuracy_score, f1_score

    N_LAYERS = 3

    def exp_z(val, wire):
        qml.RZ(-2 * val, wires=wire)

    def exp_zz1(val, wires):
        qml.CNOT(wires=wires)
        qml.RZ(-2 * val, wires=wires[1])
        qml.CNOT(wires=wires)

    def embedding(inp):
        # Four_QuantumEmbedding2 (qDNA-yonsei/Neural-Quantum-Embedding)
        for _ in range(N_LAYERS):
            for j in range(4):
                qml.Hadamard(wires=j)
            for j in range(4):
                exp_z(inp[j], j)
            for k in range(3):
                exp_zz1(inp[4 + k], [k, k + 1])
            exp_zz1(inp[7], [3, 0])

    def u_su4(params, wires):
        qml.U3(params[0], params[1], params[2], wires=wires[0])
        qml.U3(params[3], params[4], params[5], wires=wires[1])
        qml.CNOT(wires=[wires[0], wires[1]])
        qml.RY(params[6], wires=wires[0])
        qml.RZ(params[7], wires=wires[1])
        qml.CNOT(wires=[wires[1], wires[0]])
        qml.RY(params[8], wires=wires[0])
        qml.CNOT(wires=[wires[0], wires[1]])
        qml.U3(params[9], params[10], params[11], wires=wires[0])
        qml.U3(params[12], params[13], params[14], wires=wires[1])

    def qcnn_four(params):
        # QCNN_four, SU4: param1 (15) shared in layer 1, param2 (15) in layer 2
        p1, p2 = params[0:15], params[15:30]
        u_su4(p1, [0, 1]); u_su4(p1, [2, 3]); u_su4(p1, [1, 2]); u_su4(p1, [3, 0])
        u_su4(p2, [0, 2])

    dev = qml.device("default.qubit", wires=4)

    @qml.qnode(dev)
    def circuit(inp, params):
        embedding(inp)
        qcnn_four(params)
        return [qml.expval(qml.PauliZ(i)) for i in range(4)]

    def embed_batch(idxs, params):
        out = np.array([circuit(x[i], params) for i in idxs], dtype=np.float64)
        nrm = np.linalg.norm(out, axis=1, keepdims=True)
        return out / np.maximum(nrm, 1e-12)

    def probe(params, label):
        tr_s = rng.choice(tr_idx, size=min(args.n_train, len(tr_idx)), replace=False)
        te_s = rng.choice(te_idx, size=min(args.n_test, len(te_idx)), replace=False)
        e_tr = embed_batch(tr_s, params)
        e_te = embed_batch(te_s, params)
        clf = LogisticRegression(max_iter=1000).fit(e_tr, y[tr_s])
        pred = clf.predict(e_te)
        res = {"acc": float(accuracy_score(y[te_s], pred)),
               "macro_f1": float(f1_score(y[te_s], pred, average="macro")),
               "n_train_probe": int(len(tr_s)), "n_test_probe": int(len(te_s))}
        print(f"probe [{label}]: acc={res['acc']:.4f} macro-F1={res['macro_f1']:.4f} "
              f"(n_train={len(tr_s)}, n_test={len(te_s)})", flush=True)
        return res

    # Majority-class baseline on the test split
    maj = int(np.bincount(y[te_idx], minlength=3).argmax())
    maj_acc = float((y[te_idx] == maj).mean())
    print(f"majority class={maj} (0=Up,1=Stationary,2=Down), test acc={maj_acc:.4f}", flush=True)

    params0 = rng.uniform(-np.pi, np.pi, size=30)
    print("probe before training (untrained params):", flush=True)
    probe_before = probe(params0, "untrained")

    # SPSA training on a train subsample
    tr_pool = rng.choice(tr_idx, size=min(args.n_train, len(tr_idx)), replace=False)
    params = params0.copy()
    t0 = datetime.now()
    for step in range(1, args.steps + 1):
        b = rng.choice(tr_pool, size=min(args.batch_size, len(tr_pool)), replace=False)
        delta = rng.choice([-1.0, 1.0], size=params.shape)
        lp = supcon_loss(embed_batch(b, params + args.spsa_eps * delta), y[b], args.temp)
        lm = supcon_loss(embed_batch(b, params - args.spsa_eps * delta), y[b], args.temp)
        grad = (lp - lm) / (2 * args.spsa_eps) * delta
        params = params - args.spsa_lr * grad
        if step % 20 == 0 or step == 1:
            print(f"SPSA step {step}/{args.steps} loss+={lp:.4f} loss-={lm:.4f} "
                  f"| {datetime.now() - t0}", flush=True)

    print("probe after training:", flush=True)
    probe_after = probe(params, "trained")

    results = {"model": "QCC-8 pilot (4-qubit, Four_QuantumEmbedding2 + QCNN_four SU4)",
               "data": "CF_1 ZScore, Day 1 only", "n_events": int(n),
               "split": f"train 0..{sp - 1}, embargo {args.embargo}, test {sp + args.embargo}..{n - 1}",
               "n_train_rows": int(len(tr_idx)), "n_test_rows": int(len(te_idx)),
               "features": "top-2 LOB levels, cols 0..7 (ask/bid price+volume)",
               "k_index": args.k_index, "k_raw": K_RAW[args.k_index],
               "label_map": "0=Up, 1=Stationary, 2=Down (FI-2010 raw 1/2/3 minus 1)",
               "hyperparams": {"n_train_subsample": args.n_train, "n_test_probe": args.n_test,
                               "steps": args.steps, "batch_size": args.batch_size,
                               "spsa_lr": args.spsa_lr, "spsa_eps": args.spsa_eps,
                               "temp": args.temp, "seed": args.seed, "n_params": 30},
               "majority_baseline_test_acc": maj_acc,
               "probe_untrained": probe_before, "probe_trained": probe_after,
               "note": "Pilot scale only: 2000 train / 200 SPSA steps. Full QCC-8 used 5700 steps, batch 256."}
    with open(args.out, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved -> {args.out}")
    print(f"Probe trained acc={probe_after['acc']:.4f} macro-F1={probe_after['macro_f1']:.4f} "
          f"| untrained acc={probe_before['acc']:.4f} macro-F1={probe_before['macro_f1']:.4f} "
          f"| majority {maj_acc:.4f}")


if __name__ == "__main__":
    main()
