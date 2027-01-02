#!/bin/bash
source experiments/history_repair/env.sh
arm=$1
shift
n=$#
rank=${SHARD:-0}
for g in "$@"; do
  stem="$OUT/eval.$arm.$rank"
  nohup setsid /opt/conda/bin/python -B -u "$HR/on_card.py" "$g" /tmp/rsi_partial/env/bin/python -B -u "$HR/decode_history.py" "$arm" "$rank" "${PARTS:-$n}" </dev/null >>"$stem.log" 2>&1 &
  echo $! >"$stem.pid"
  echo "$arm" "$rank" "$g" $!
  rank=$((rank+1))
done
