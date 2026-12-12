#!/usr/bin/env bash
# tlob: both norms, one after the other, on GPU=$GPU (default 6).
#   GPU=6 bash run_tlob.sh
#   tmux new -s tlob -d 'GPU=6 bash run_tlob.sh'
cd "$(dirname "$0")"
export CUDA_VISIBLE_DEVICES=${GPU:-6}
mkdir -p results
for norm in zscore decpre; do
  out="results/tlob_aapl_ca10_theta5.1e-05_frq10_${norm}_1m.json"
  if [ -f "$out" ]; then echo "SKIP (done): $out"; continue; fi
  echo "--- tlob / $norm on GPU $CUDA_VISIBLE_DEVICES ---"
  python3 train_tlob_aapl_prebuilt.py --norm "$norm" --patience 20 2>&1 | tee "train_tlob_${norm}_1m.log"
done
echo "tlob: DONE"
