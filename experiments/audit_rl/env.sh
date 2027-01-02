set -eu
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
export OUT="${OUT:-$PWD/runs/full_rl/audit-game-01}"
source experiments/weak_repair/env.sh
export PYTHONPATH="$PWD/experiments/audit_rl:$PYTHONPATH"
