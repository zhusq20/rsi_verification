#!/bin/bash
set -euo pipefail
source "$(dirname "$0")/env.sh"
cd experiments/partial_rl
gpu=$1
exec 9>"$WORK/${OUT##*/}/local.lock"
flock -n 9 || exit 1
while [[ ! -s "$OUT/candidates.json" || ! -s "$OUT/base/probes-0.json" ]]; do sleep 20; done
[[ ! -s "$OUT/local-summary.csv" ]] || exit 0
while (( $(nvidia-smi -i "$gpu" --query-gpu=memory.used --format=csv,noheader,nounits) > 512 )); do sleep 20; done
export LD_LIBRARY_PATH=/lib64 CUDA_VISIBLE_DEVICES="$gpu"
exec "$SLIME_PY" -u local_control.py
