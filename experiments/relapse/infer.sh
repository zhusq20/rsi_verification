#!/bin/bash
source experiments/relapse/env.sh
name=$1
g=$2
py=/tmp/rsi_partial/env/bin/python
script=greedy_rx.py
if [[ $name == draw_* ]];then py="$SLIME_PY";script=draw_rx.py;fi
exec /opt/conda/bin/python -B -u "$HR/on_card.py" "$g" "$py" -B -u "$RX/$script" "$name"
