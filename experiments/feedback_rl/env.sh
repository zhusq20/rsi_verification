source "$(dirname "${BASH_SOURCE[0]}")/../hidden_rl/slime_env.sh"
export PYTHONPATH="$PWD/experiments/feedback_rl:$PYTHONPATH"
export STUDY="${STUDY:-$PWD/runs/full_rl/feedback-01}"
