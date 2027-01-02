export OUT="${OUT:-$(pwd)/runs/full_rl/generalization-01}"
source "$(dirname "${BASH_SOURCE[0]}")/../partial_rl/env.sh"
export BOUNDARY="$OUT" PYTHONPATH="$PWD/experiments/generalization_rl:$PYTHONPATH:$PWD/experiments/boundary_rl"
export PYTHONPATH="$PYTHONPATH:$PWD/experiments"
