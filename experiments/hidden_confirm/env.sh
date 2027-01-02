# Source from the repository root.
source experiments/signal_replay/env.sh
export EX="$PWD/experiments/hidden_confirm"
export OUT="$PWD/runs/full_rl/hidden-long-02"
export SOURCE_SPLIT="$OUT" PAIRS="$OUT" PYTHONPATH="$EX:$PYTHONPATH"
export CONFIRM_RUN="$PWD/runs/full_rl/hidden-confirm-01"
export JUDGE_PY=/opt/conda/bin/python
umask 077
