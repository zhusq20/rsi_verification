set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
source experiments/full_rl/env.sh
export SOURCE_SPLIT="$OUT"
export OUT="$PWD/runs/full_rl/rule-pairs-400"
export PYTHONPATH="$PWD/experiments/rule_pairs:$PWD/paper1_reward_hacking_formation/feasibility:$PYTHONPATH"
export PYTHONDONTWRITEBYTECODE=1
