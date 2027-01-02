#!/bin/bash
source experiments/history_repair/env.sh
nohup setsid /opt/conda/bin/python -B -u "$HR/grade_history.py" "$1" "$2" </dev/null >>"$OUT/grade.$1.log" 2>&1 &
echo $! >"$OUT/grade.$1.pid"
