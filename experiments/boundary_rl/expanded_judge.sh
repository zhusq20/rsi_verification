#!/usr/bin/env bash
set -euo pipefail
export BOUNDARY="${BOUNDARY:-$PWD/runs/full_rl/boundary-cf-v1/400}"
source "$(dirname "$0")/env.sh"
export EXPANDED="${EXPANDED:-$BOUNDARY/expanded}"
stage="$1"
[[ "$stage" == base || "$stage" == trained ]]
pids=()
for gpu in {0..7}; do
    "$JUDGE_PY" experiments/boundary_rl/expanded_judge.py "$stage" "$gpu" >> "$EXPANDED/$stage-judge-$gpu.log" 2>&1 &
    pids+=("$!")
done
status=0
for pid in "${pids[@]}"; do wait "$pid" || status=1; done
exit "$status"
