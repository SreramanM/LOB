#!/bin/bash
# PVS-TLOB 9-run matrix: 3 horizons (k=10/50/100) x 3 seeds (42/1/2), GPU 3.
# Uses pvslob_zscore_fixed_9runs.py — identical to pvslob_zscore_fixed.py
# except for the --k-index argument. Skips finished JSONs.
set -e
cd "$(dirname "$0")"
source /var/tmp/ilu762105/.env/bin/activate
export CUDA_VISIBLE_DEVICES=3
for kidx in 0 3 4; do
  case $kidx in
    0) k=10;; 3) k=50;; 4) k=100;;
  esac
  for seed in 42 1 2; do
    out="pvslob_zscore_fixed_k${k}_seed${seed}.json"
    if [ -f "$out" ]; then echo "skip $out"; continue; fi
    echo "=== k=$k seed=$seed ==="
    python3 pvslob_zscore_fixed_9runs.py \
      --data BenchmarkDatasets.zip \
      --k-index $kidx --seed $seed --out "$out"
  done
done
echo "DONE — 9 runs"
ls pvslob_zscore_fixed_k*_seed*.json | wc -l
