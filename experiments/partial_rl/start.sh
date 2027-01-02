#!/bin/bash
set -euo pipefail
source "$(dirname "$0")/env.sh"
cd experiments/partial_rl
export RUN_PY="$SLIME_PY" LD_LIBRARY_PATH=/lib64
for job in "$@"; do
    read -r arm gpu <<< "$job"
    used=$(nvidia-smi -i "$gpu" --query-gpu=memory.used --format=csv,noheader,nounits)
    if ((used>512));then echo "$gpu busy, $arm pending"; continue;fi
    if [[ -e "$OUT/$arm.pid" ]] && kill -0 "$(cat "$OUT/$arm.pid")" 2>/dev/null; then echo "$arm running";continue;fi
    CUDA_VISIBLE_DEVICES="$gpu" nohup setsid "${RUN_PY:-python}" -u run.py "$arm" >> "$OUT/$arm.log" 2>&1 </dev/null &
    echo $! > "$OUT/$arm.pid"
    echo "$arm gpu $gpu pid $!"
done
