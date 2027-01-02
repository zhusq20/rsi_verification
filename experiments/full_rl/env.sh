export WORK=/tmp/rsifull
source "$WORK/env/bin/activate"
export LD_LIBRARY_PATH="/lib64:${LD_LIBRARY_PATH:-}" PYTHONPATH="$PWD/experiments/tango:$PWD/research_notes/repair_study:$PWD/experiments/full_rl"
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 PYTHONUNBUFFERED=1
export OUT="$PWD/runs/full_rl/qwen3-400" MODEL="$WORK/data/models/Qwen3-1.7B"
export NCCL_IB_DISABLE=1 NCCL_SOCKET_IFNAME=lo
