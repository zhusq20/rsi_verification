#!/usr/bin/env bash
set -euo pipefail
export BOUNDARY="${BOUNDARY:-$PWD/runs/full_rl/boundary-cf-v1/400}"
source "$(dirname "$0")/env.sh"
[[ "$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | awk '$1>512{n++}END{print n+0}')" == 0 ]]
export CALIBRATION_SPLIT="${CALIBRATION_SPLIT:-train}"
case "$CALIBRATION_SPLIT" in
    train) dest="$BOUNDARY/difficulty" ;;
    eval) dest="$BOUNDARY/eval-difficulty" ;;
    *) exit 2 ;;
esac
mkdir -p "$dest"
pids=()
for rank in {0..7}; do
    if [[ -e "$dest/complete-$rank.json" ]]; then continue; fi
    CUDA_VISIBLE_DEVICES="$rank" "$SLIME_PY" experiments/boundary_rl/calibrate.py "$rank" >> "$dest/rank-$rank.log" 2>&1 &
    pids+=("$!")
done
status=0
for pid in "${pids[@]}"; do wait "$pid" || status=1; done
exit "$status"
