source "$(dirname "${BASH_SOURCE[0]}")/env.sh"
export HSL="${HSL:-/tmp/hsl}" JUDGE_PY="$WORK/env/bin/python"
export PYTHONPATH="$PYTHONPATH:$HSL/s24" LD_LIBRARY_PATH=/lib64
export TORCH_COMPILE_DISABLE=1 MAX_JOBS=4 TQDM_DISABLE=1
export SLIME_PY="$HSL/dry/bin/python"
