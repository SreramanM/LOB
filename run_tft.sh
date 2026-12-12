#!/usr/bin/env bash
# tft: both norms, one after the other, on GPU=$GPU (default 6).
#   GPU=6 bash run_tft.sh
#   tmux new -s tft -d 'GPU=6 bash run_tft.sh'
cd "$(dirname "$0")"
export CUDA_VISIBLE_DEVICES=${GPU:-6}
mkdir -p results
for norm in zscore decpre; do
  out="results/tft_aapl_ca10_theta5.1e-05_frq10_${norm}_1m.json"
  if [ -f "$out" ]; then echo "SKIP (done): $out"; continue; fi
  echo "--- tft / $norm on GPU $CUDA_VISIBLE_DEVICES ---"
  python3 train_tft_aapl_prebuilt.py --norm "$norm" --patience 20 2>&1 | tee "train_tft_${norm}_1m.log"
done
echo "tft: DONE"
