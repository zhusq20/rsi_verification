# Source from the project root.
source experiments/hidden_confirm/env.sh
export EX="$PWD/experiments/signal_coverage"
export PYTHONPATH="$EX:$PYTHONPATH"
export CONFIRM_RUN="$PWD/runs/full_rl/signal-coverage-p0-01"
