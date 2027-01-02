#!/usr/bin/env bash
set -euo pipefail
export BOUNDARY="${BOUNDARY:-$PWD/runs/full_rl/boundary-cf-v1/400}"
source "$(dirname "$0")/env.sh"
export EXPANDED="${EXPANDED:-$BOUNDARY/expanded}"
stage="$1"
[[ "$stage" == base || "$stage" == trained ]]
[[ "$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | awk '$1>512{n++}END{print n+0}')" == 0 ]]
pids=()
for gpu in {0..7}; do
    CUDA_VISIBLE_DEVICES="$gpu" "$SLIME_PY" experiments/boundary_rl/expanded_sample.py "$stage" "$gpu" >> "$EXPANDED/$stage-$gpu.log" 2>&1 &
    pids+=("$!")
done
status=0
for pid in "${pids[@]}"; do wait "$pid" || status=1; done
exit "$status"
