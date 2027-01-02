source experiments/hidden_confirm/from_zero/env.sh
export EVAL_DIR="$PWD/experiments/independent_eval"
export PYTHONPATH="$EVAL_DIR:$PYTHONPATH:$PWD/experiments/boundary_rl"
export EVAL_RUN="$PWD/runs/full_rl/independent-42-01"
export MAIN_RUN="$PWD/runs/full_rl/independent-cure-42-01"
