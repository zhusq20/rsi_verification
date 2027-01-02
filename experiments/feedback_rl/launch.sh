#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/env.sh"
launch_study_worker() {
    local label="$1" cards="$2"
    shift 2
    local log="$STUDY/$label.log"
    (set -C; : > "$log")
    CUDA_VISIBLE_DEVICES="$cards" nohup setsid "$@" >> "$log" 2>&1 </dev/null &
    echo "$!" > "$STUDY/$label.pid"
    echo "$label GPUs $cards PID $!"
}
case "$1" in
p2)
    for seed in 42 137; do
        if [[ "$seed" == 42 ]]; then cards=4,5; else cards=6,7; fi
        launch_study_worker "p2-$seed" "$cards" "$SLIME_PY" -m torch.distributed.run --master_addr=127.0.0.1 --master_port=$((29000+seed)) --nproc_per_node=2 experiments/feedback_rl/p2.py "$seed"
    done ;;
p1)
    for gpu in 0 1 2 3; do
        launch_study_worker "p1-$gpu" "$gpu" "$SLIME_PY" experiments/feedback_rl/p1.py "$gpu"
    done ;;
eval)
    for gpu in 0 1 2 3 4 5 6 7; do
        launch_study_worker "eval-$gpu" "$gpu" "$JUDGE_PY" experiments/feedback_rl/after.py "$gpu"
    done ;;
monitor)
    launch_study_worker monitor "" "$JUDGE_PY" experiments/feedback_rl/report.py --watch ;;
*) exit 2 ;;
esac
