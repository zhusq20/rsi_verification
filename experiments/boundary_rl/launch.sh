#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/env.sh"
test -f "$BOUNDARY/plan.json"
[[ "$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | awk '$1>512{n++}END{print n+0}')" == 0 ]]
for job in '42 regular 0,1 29610' '42 boundary 2,3 29611' '137 regular 4,5 29612' '137 boundary 6,7 29613'; do
    read -r seed arm cards port <<< "$job"
    log="$BOUNDARY/$seed-$arm.log"
    (set -C; : > "$log")
    CUDA_VISIBLE_DEVICES="$cards" nohup setsid "$SLIME_PY" -m torch.distributed.run --master_addr=127.0.0.1 --master_port="$port" --nproc_per_node=2 experiments/boundary_rl/run_pair.py "$seed" "$arm" >> "$log" 2>&1 </dev/null &
    echo "$!" > "$log.pid"
    echo "$seed $arm GPUs $cards PID $!"
done
