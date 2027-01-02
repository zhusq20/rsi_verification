set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
source experiments/transfer/env.sh
export OUT="$PWD/runs/full_rl/hidden-long-02"
export PYTHONPATH="$PWD/experiments/hidden_rl:$PYTHONPATH"
