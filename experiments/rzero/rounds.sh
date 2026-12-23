#!/usr/bin/env bash
set -euo pipefail
helpers=$(cd "$(dirname "$0")" && pwd)
logs="$STORAGE_PATH/logs"
mkdir -p "$logs"
q=$BASE
s=$BASE
for gen in 1 2; do
    export RZERO_SOLVER=$s
    echo "Round $gen | Challenger $q | Solver $s"
    bash "$helpers/train.sh" questioner "$q" "q$gen" "$STORAGE_PATH/prompts.parquet" >"$logs/q$gen.log" 2>&1
    q=$STORAGE_PATH/models/q$gen/global_step_2/actor/huggingface
    bash "$helpers/pool.sh" "$q" "$s" "pool$gen" >"$logs/pool$gen.log" 2>&1
    bash "$helpers/train.sh" solver "$s" "s$gen" "$STORAGE_PATH/generated_question/pool$gen.parquet" >"$logs/s$gen.log" 2>&1
    s=$STORAGE_PATH/models/s$gen/global_step_2/actor/huggingface
    bash "$helpers/evaluate.sh" "$s" "s$gen"
    echo "Round $gen complete | $s"
done
