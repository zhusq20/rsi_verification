# Source from the repository root. Keep GPUs masked until the idle-card runner assigns one.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
export REPLAY_SEED="${REPLAY_SEED:-42}"
export REPLAY_TAG="${REPLAY_TAG:-01}"
export P0_NAME="p0-codecontests-replay-${REPLAY_TAG}-s${REPLAY_SEED}"
# The P0 utility modules describe the original seed-42 prefix. The new
# schedule, sampling and replay streams use REPLAY_SEED explicitly.
export RSI_TRAIN_SEED=42
source experiments/p0_codecontests/env.sh
export EX="$PWD/experiments/signal_replay"
export PYTHONPATH="$EX:$PYTHONPATH"
export CUDA_VISIBLE_DEVICES="" CUDA_DEVICE_ORDER=PCI_BUS_ID
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=2
ulimit -c 0
