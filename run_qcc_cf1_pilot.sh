#!/bin/bash
# run_qcc_cf1_pilot.sh — QCC-8 SupCon pilot on CF_1 (Day 1 only), 1 run
# NEXT ROUND ONLY — do not launch while the Final4 45-run matrix is
# still going (same GPU box, GPU 6). Run after it completes.
# Code: qcc_cf1_pilot.py. CF_1 ZScore, 80/20 chronological split,
# embargo 100, 8 features (top two LOB levels), k=100 (k-index 4),
# SupCon + SPSA, pilot scale: 2000 train snapshots, 200 SPSA steps,
# batch 64. Main metric is the linear probe (trained vs untrained),
# not the CatBoost delta.
#
# First check PennyLane is in the box venv:
#   source /var/tmp/ilu762105/.env/bin/activate
#   python3 -c "import pennylane; print(pennylane.__version__)"
# If missing: pip install pennylane scikit-learn  (then re-run)
#
# Copy qcc_cf1_pilot.py + this file to the box, then launch with ONE command:
#   tmux new -s qcc-cf1 -d 'bash run_qcc_cf1_pilot.sh'
#
# Output: qcc_cf1_pilot_k100_seed42.json
set -u
cd "$(dirname "$0")"
source /var/tmp/ilu762105/.env/bin/activate
DATA=/var/tmp/ilu762105/BenchmarkDatasets.zip
GPU=${GPU:-6}
export CUDA_VISIBLE_DEVICES=$GPU
python3 qcc_cf1_pilot.py --data "$DATA" --k-index 4 --seed 42 --out qcc_cf1_pilot_k100_seed42.json
echo "DONE: qcc_cf1_pilot_k100_seed42.json"
