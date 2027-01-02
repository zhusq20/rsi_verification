set -eu
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
export OUT="${OUT:-$PWD/runs/full_rl/weak-repair-01}"
source experiments/partial_rl/env.sh
export PYTHONPATH="$PWD/experiments/weak_repair:$PYTHONPATH"
