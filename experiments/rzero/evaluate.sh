#!/usr/bin/env bash
set -euo pipefail
model=$1
label=$2
CUDA_VISIBLE_DEVICES="$RZERO_JUDGE_GPU" python evaluation/generate.py --model "$model" --dataset math \
    > "$STORAGE_PATH/logs/math_$label.log" 2>&1
cp "$STORAGE_PATH/evaluation/${model//\//_}/results_math.json" "$STORAGE_PATH/evaluation/$label.json"
