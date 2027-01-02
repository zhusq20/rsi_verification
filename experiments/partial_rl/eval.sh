#!/bin/bash
set -euo pipefail
source "$(dirname "$0")/env.sh"
cd experiments/partial_rl
arm="$1"
shift
rank=0
for gpu in "$@";do
    used=$(nvidia-smi -i "$gpu" --query-gpu=memory.used --format=csv,noheader,nounits)
    if ((used>512));then echo "$gpu busy, $arm $rank pending"; rank=$((rank+1));continue;fi
    prefix="$OUT/eval-$arm-$rank-$#"
    LD_LIBRARY_PATH=/lib64 CUDA_VISIBLE_DEVICES="$gpu" nohup setsid "$SLIME_PY" -u evaluate.py "$arm" "$rank" "$#" >> "$prefix.log" 2>&1 </dev/null &
    echo $! > "$prefix.pid"
    echo "$arm part $rank/$# gpu $gpu pid $!"
    rank=$((rank+1))
done
