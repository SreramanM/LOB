#!/usr/bin/env bash
# deeplob: both norms, one after the other, on GPU=$GPU (default 6).
#   GPU=6 bash run_deeplob.sh
#   tmux new -s deeplob -d 'GPU=6 bash run_deeplob.sh'
cd "$(dirname "$0")"
export CUDA_VISIBLE_DEVICES=${GPU:-6}
mkdir -p results
for norm in zscore decpre; do
  out="results/deeplob_aapl_ca10_theta5.1e-05_f32_frq10_${norm}_1m.json"
  if [ -f "$out" ]; then echo "SKIP (done): $out"; continue; fi
  echo "--- deeplob / $norm on GPU $CUDA_VISIBLE_DEVICES ---"
  python3 train_deeplob_aapl_prebuilt.py --norm "$norm" --patience 20 2>&1 | tee "train_deeplob_${norm}_1m.log"
done
echo "deeplob: DONE"
