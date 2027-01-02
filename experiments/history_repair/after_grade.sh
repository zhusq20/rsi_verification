#!/bin/bash
source experiments/history_repair/env.sh
arm=$1
for (( j=0; j<1000; j++ )); do
  if [[ -f "$OUT/evaluation/$arm/summary.json" ]]; then
     exec /opt/conda/bin/python -B -u "$HR/check_behavior.py" "$arm"
  fi
  sleep 4
done
exit 1
