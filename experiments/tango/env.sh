# Source from the repository root. Leave other Ray jobs and engines alone.
export SLIME_N_ROOT="${SLIME_N_ROOT:-$PWD/runs/tango/slime-n}"
export PYTHONPATH="$PWD/experiments/tango:$SLIME_N_ROOT${PYTHONPATH:+:$PYTHONPATH}"
export TORCH_COMPILE_DISABLE=1 HF_HUB_OFFLINE=1 WANDB_MODE=disabled PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
