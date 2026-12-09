#!/usr/bin/env bash
# run_pvslob_v1v2_sched.sh — PVSLOB V2 + V1 ONLY, WITH the DeepLOB-style LR scheduler
# =====================================================================================
# Same as run_pvslob_v1v2.sh but V3 is not touched at all, and the two model
# codes are the *_sched versions: Adam + CosineAnnealingLR exactly as in
# deeplob.py (T_max = epochs, eta_min = lr * 0.01, stepped once per epoch).
# The scheduler is ON by default in the codes; this runner does not pass
# --no-scheduler.
#
# RECIPE (top variables): the full DeepLOB recipe, set Dec 9 —
# lr 1e-2, batch 64, patience 10, cosine schedule to eta_min = lr * 0.01.
#
# RUN IN ITS OWN FOLDER on the box (e.g. ~/pvslob-v1v2-sched/) so the result
# JSON names do not collide with the constant-LR runs in ~.
#
# Launch:
#   tmux new -s pvslob-v1v2-sched -d 'GPU=6 bash run_pvslob_v1v2_sched.sh'
# Check:
#   tmux capture-pane -t pvslob-v1v2-sched -p | tail -20
#   ls pvslob_v2_crossattn_zscore_*_results.json pvslob_v1_concat_zscore_*_results.json
set -e
cd "$(dirname "$0")"

GPU=${GPU:-3}
export CUDA_VISIBLE_DEVICES=$GPU

EPOCHS=100
BATCH=64
PATIENCE=10
LR_V1V2=1e-2

source /var/tmp/ilu762105/.env/bin/activate

DATA=/var/tmp/ilu762105/BenchmarkDatasets.zip
if [ ! -f "$DATA" ]; then
  echo "ERROR: $DATA not found"
  exit 1
fi

echo "============================================================"
echo "PVSLOB V2+V1 (scheduler ON) | GPU=$GPU | data=$DATA"
echo "epochs=$EPOCHS batch=$BATCH lr=$LR_V1V2 patience=$PATIENCE"
echo "============================================================"

run_one () {
  local script=$1; local prefix=$2; local lr=$3
  for K in 0 3 4; do
    case $K in
      0) KNAME=k10 ;;
      3) KNAME=k50 ;;
      4) KNAME=k100 ;;
    esac
    for SEED in 42 1 2; do
      local out="${prefix}_zscore_${KNAME}_s${SEED}_results.json"
      if [ -f "$out" ]; then
        echo "skip $out (already done)"
      else
        echo "--- $script | k_index=$K | seed=$SEED ---"
        python3 "$script" --data "$DATA" --norm Zscore \
          --k-index "$K" --seed "$SEED" \
          --epochs $EPOCHS --batch-size $BATCH --lr "$lr" --patience $PATIENCE
      fi
    done
  done
}

echo ""
echo "############################################################"
echo "# V2: CNN StreamEncoder + CrossAttentionFusion + LSTM (sched)"
echo "############################################################"
run_one pvslob_v2_crossattn.py pvslob_v2_crossattn "$LR_V1V2"

echo ""
echo "############################################################"
echo "# V1: CNN StreamEncoder + Concat + LSTM (sched)"
echo "############################################################"
run_one pvslob_v1_concat.py pvslob_v1_concat "$LR_V1V2"

echo ""
echo "============================================================"
echo "DONE."
echo "  V2: $(ls pvslob_v2_crossattn_zscore_k*_s*_results.json 2>/dev/null | wc -l) / 9"
echo "  V1: $(ls pvslob_v1_concat_zscore_k*_s*_results.json    2>/dev/null | wc -l) / 9"
echo "============================================================"
