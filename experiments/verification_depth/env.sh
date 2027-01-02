# Source from the repository root.
source experiments/hidden_confirm/env.sh
export DEPTH_DIR="$PWD/experiments/verification_depth"
export PYTHONPATH="$DEPTH_DIR:$PYTHONPATH"
export CONFIRM_RUN="$PWD/runs/full_rl/verification-depth-01"
export PYTHONDONTWRITEBYTECODE=1
