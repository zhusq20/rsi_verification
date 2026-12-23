#!/usr/bin/env bash
set -euo pipefail
questioner=$1
solver=$2
name=$3
export CUDA_VISIBLE_DEVICES=$RZERO_JUDGE_GPU
python question_generate/question_generate.py --model "$questioner" --num_samples "${4:-64}" --suffix 0 --save_name "$name"
python question_evaluate/evaluate.py --model "$solver" --suffix 0 --save_name "$name"
python question_evaluate/upload.py --experiment_name "$name" --min_score 0.3 --max_score 0.8
python "$(dirname "$0")/audit.py" "$STORAGE_PATH/generated_question" "$name" | tee "$STORAGE_PATH/logs/$name.selection.json"
