set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
export OUT="$PWD/runs/full_rl/${P0_NAME:-p0-codecontests-01}"
source experiments/partial_rl/env.sh
export PYTHONPATH="$PWD/experiments/p0_codecontests:$PYTHONPATH:$PWD"
export LD_LIBRARY_PATH=/lib64 PYTHONUNBUFFERED=1 FLASH_ATTENTION_DETERMINISTIC=1
export NCCL_IB_DISABLE=1 NCCL_SOCKET_IFNAME=lo
