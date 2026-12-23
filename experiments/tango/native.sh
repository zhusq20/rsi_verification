#!/usr/bin/env bash
# Run from rsi_verification on a private 2-GPU Ray allocation. No global cleanup.
set -euo pipefail
source experiments/tango/env.sh
out=$(realpath -m "${1:?choose a new output directory}")
export OUTPUT_DIR="$out"
python - <<'PY'
import os
from pathlib import Path
import subprocess
from core import prepare_data, policies, SLIME_REV
root = Path(os.environ["SLIME_N_ROOT"])
if subprocess.check_output(["git","-C",root,"rev-parse","HEAD"],text=True).strip()!=SLIME_REV:
    raise RuntimeError("Incorrect slime-n version")
dest = Path(os.environ["OUTPUT_DIR"])
dest.mkdir(parents=True, exist_ok=False)
prepare_data(Path("runs/tango/datasets"),42,16,8,dest)
policies(root,dest,Path("data/models/Qwen3-1.7B").resolve(),4,4,4,1e-6)
PY
if [[ ${PREPARE_ONLY:-0} = 1 ]]; then exit 0; fi
: "${RAY_ADDRESS:?Set RAY_ADDRESS to the private allocation, with PYTHONPATH inherited on workers}"
cd "$SLIME_N_ROOT"
source scripts/models/qwen3-1.7B.sh
export CUDA_DEVICE_MAX_CONNECTIONS=1
exec python train_multi_policy.py --colocate "${MODEL_ARGS[@]}" \
    --config "$out/policies.yaml" --save-interval 1 --dump-details "$out/details" \
    --custom-generate-function-path tango_rollout.generate \
    --custom-reward-post-process-path core.normalize \
    --prompt-data "$out/train.jsonl" --input-key prompt --label-key label \
    --num-rollout 4 --rollout-batch-size 4 --n-samples-per-prompt 4 \
    --disable-rollout-trim-samples --rollout-max-context-len 4096 \
    --rollout-max-response-len 768 --balance-data
