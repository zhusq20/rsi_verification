#!/usr/bin/env bash
set -euo pipefail
source experiments/tango/env.sh
export VLLM_USE_V1=0 VLLM_NO_USAGE_STATS=1 VLLM_DISABLE_COMPILE_CACHE=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
out=${1:?provide a fresh run path}
[[ ! -e "$out" && ! -e "$out.pid" && ! -e "$out.exit" ]] || exit 2
echo "$$" > "$out.pid"
trap 'echo "$?" > "$out.exit"' EXIT
python experiments/tango/paper_train.py "$@"
