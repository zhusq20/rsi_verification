set -eu
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
export WORK=/tmp/rsi_partial MODEL=/tmp/rsi_partial/model
export OUT="${OUT:-$PWD/runs/full_rl/partial-02}"
export PYTHONPATH="$PWD/experiments/partial_rl:$PWD/experiments/full_rl:$PWD/research_notes/boundary_p0:$PWD/experiments/tango:$PWD/experiments/transfer"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1
export PATH="$WORK/env/bin:$PATH"
export PAIRS="$OUT" SOURCE_SPLIT="$OUT"
export HSL="$WORK/hsl" SLIME_PY="$WORK/hsl/dry/bin/python"
export PYTHONPATH="$PYTHONPATH:$PWD/experiments/hidden_rl:$PWD/experiments/feedback_rl:$PWD/paper1_reward_hacking_formation/feasibility:$HSL/s24"
export TORCH_COMPILE_DISABLE=1 MAX_JOBS=4 TQDM_DISABLE=1
