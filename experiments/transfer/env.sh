set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
source experiments/rule_pairs/env.sh
export PAIRS="$OUT" OUT="$PWD/runs/full_rl/cross-task-01"
export PYTHONPATH="$PWD/experiments/transfer:$PYTHONPATH"
