#!/bin/bash
source experiments/ww_repair/env.sh "$1"
gpu=$2
/opt/conda/bin/python -B "$WW_DIR/replica.py"
if [[ ! -e "$OUT/WW/complete.json" ]]; then
    /opt/conda/bin/python -B -u "$HR/on_card.py" "$gpu" "$SLIME_PY" -B -u "$WW_DIR/train_ww.py" >> "$OUT/WW.log" 2>&1
fi
test -f "$OUT/WW/complete.json"
