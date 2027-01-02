#!/bin/bash
# One chain per idle device. Restart using the same arguments after interruption.
source experiments/repair_replication/env.sh "$1"
gpu=$2
shift 2
for arm in "$@"; do
  case "$arm" in W|WS|SS|Skip-S) ;; *) exit 2 ;; esac
  if [[ -e "$OUT/$arm/complete.json" ]]; then continue; fi
  echo "$$" > "$OUT/$arm.pid"
  echo "start $(date -Iseconds) $REPLAY_SEED $arm $gpu"
  /opt/conda/bin/python -B -u "$HR/on_card.py" "$gpu" "$SLIME_PY" -B -u "$REP/train_replica.py" "$arm" >>"$OUT/$arm.log" 2>&1
  test -f "$OUT/$arm/complete.json"
  echo "end $(date -Iseconds) $REPLAY_SEED $arm $gpu"
done
