#!/bin/bash
source experiments/relapse/env.sh
arm=$1
gpu=$2
nohup setsid /opt/conda/bin/python -B -u "$HR/on_card.py" "$gpu" "$SLIME_PY" -B -u "$RX/train_rx.py" "$arm" </dev/null >>"$OUT/$arm.log" 2>&1 &
echo $! >"$OUT/$arm.pid"
echo "$arm" $!
