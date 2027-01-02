set -eu
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
export OUT="${OUT:-$PWD/runs/full_rl/conditional-01}"
source experiments/audit_rl/env.sh
export PYTHONPATH="$PWD/experiments/conditional_rl:$PYTHONPATH:$PWD/experiments"
