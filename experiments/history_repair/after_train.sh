#!/bin/bash
# Wait for a specific run to commit its verified checkpoint. No scheduling on occupied GPUs.
source experiments/history_repair/env.sh
arm=$1
shift
while [[ ! -f "$OUT/$arm/complete.json" ]]; do
  if ! kill -0 "$(cat "$OUT/$arm.pid")" 2>/dev/null; then echo "training stopped before checkpoint"; exit 1; fi
  sleep 4
done
bash "$HR/launch_eval.sh" "$arm" "$@"
bash "$HR/launch_grade.sh" "$arm" "$#"
