set -eu
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
export OUT="${OUT:-$PWD/runs/full_rl/tied-01}"
source experiments/partial_rl/env.sh
export PYTHONPATH="$PWD/experiments/tied_rl:$PYTHONPATH"
