#!/usr/bin/env bash
# run_deeplob_aapl_ca10.sh — DeepLOB AAPL, ca10 label, 5-threshold sweep
# =======================================================================
# Thetas (settled Dec 2, re-confirmed Dec 9): centre 7e-05 (the ca4
# 4.5e-05 scaled by sqrt(10/4) ~ 1.6x), two smaller, two higher:
#   3e-05, 4e-05, 6e-05, 7e-05, 9e-05 (user set, Dec 9)
# Everything else is the code's own DeepLOB recipe: Adam lr 1e-2,
# CosineAnnealingLR (already in deeplob_aapl_office.py), batch 64,
# 100 epochs, seed 42 — with patience 20 (user set, Dec 9).
# Each JSON records per-class F1
# (test_report), macro F1 (test_f1) and the full epoch history, so
# loss curves are plotted from the JSONs afterwards.
#
# DATA: the box holds Mar 3-5 only, so this trains on Mar 3+4 and
# splits Mar 5 (20% val / embargo / test). For the full setup, fetch
# Mar 6, 7, 10 first and set TRAIN_DAYS / SPLIT_DAY back to defaults.
#
# Launch (from the folder with deeplob_aapl_office.py):
#   tmux new -s deeplob-aapl -d 'GPU=6 bash run_deeplob_aapl_ca10.sh'
# Progress:
#   ls results/deeplob_aapl_ca10_theta*.json | wc -l   (5 when done)
set -e
cd "$(dirname "$0")"

GPU=${GPU:-6}
export CUDA_VISIBLE_DEVICES=$GPU

FILTERS=32
TRAIN_DAYS="20250303 20250304"
SPLIT_DAY=20250305
THETAS="3e-05 4e-05 6e-05 7e-05 9e-05"

source /var/tmp/ilu762105/.env/bin/activate

echo "============================================================"
echo "DeepLOB AAPL ca10 sweep | GPU=$GPU | filters=$FILTERS"
echo "train=$TRAIN_DAYS | split=$SPLIT_DAY | thetas: $THETAS"
echo "============================================================"

for T in $THETAS; do
  echo ""
  echo "--- theta=$T ---"
  python3 deeplob_aapl_office.py --label ca10 --theta "$T" \
    --filters $FILTERS --patience 20 \
    --train-days $TRAIN_DAYS --split-day $SPLIT_DAY
done

echo ""
echo "============================================================"
echo "DONE: $(ls results/deeplob_aapl_ca10_theta*.json 2>/dev/null | wc -l) / 5"
echo "============================================================"
