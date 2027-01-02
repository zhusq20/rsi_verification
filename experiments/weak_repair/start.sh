#!/bin/bash
set -euo pipefail
source "$(dirname "$0")/env.sh"
cd experiments/weak_repair
for pair in "$@"; do
    read -r arm gpu <<<"$pair"
    used=$(nvidia-smi -i "$gpu" --query-gpu=memory.used --format=csv,noheader,nounits)
    if ((used>512));then echo "GPU $gpu busy";continue;fi
    if [[ -f "$OUT/$arm.pid" ]] && kill -0 "$(cat "$OUT/$arm.pid")" 2>/dev/null;then echo "already running $arm";continue;fi
    CUDA_VISIBLE_DEVICES="$gpu" LD_LIBRARY_PATH=/lib64 nohup setsid "$SLIME_PY" -u train_repair.py "$arm" >>"$OUT/$arm.log" 2>&1 </dev/null &
    echo $! >"$OUT/$arm.pid"
    echo "$arm gpu $gpu pid $!"
done
