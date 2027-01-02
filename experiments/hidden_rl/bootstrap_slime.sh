#!/usr/bin/env bash
# Standalone environment for this node. Keep the original judge and audit venv.
set -euo pipefail
HSL=${HSL:-/tmp/hsl}
mkdir -p "$HSL"
if ! command -v uv >/dev/null; then
  python -m pip install -t "$HSL/utils" uv==0.14.0
  export PATH="$HSL/utils/bin:$PATH"
fi
if [[ ! -d "$HSL/s24" ]]; then
  git clone --branch v0.2.4 --depth 1 https://github.com/THUDM/slime.git "$HSL/s24"
fi
test "$(git -C "$HSL/s24" rev-parse HEAD)" = bd217a63f113d74488170914e4d39e68c12e8cf0
if [[ ! -x "$HSL/dry/bin/python" ]]; then
  uv venv --python 3.11 "$HSL/dry"
fi
uv pip install --python "$HSL/dry/bin/python" --exclude-newer 2026-02-10 --default-index https://pypi.org/simple \
  sglang==0.5.5 'numpy<2' accelerate 'ray[default]==2.49.2' omegaconf wandb \
  sglang-router==0.2.4 'setuptools<81' 'httpx[http2]' pylatexenc qwen_vl_utils numba \
  tensorboard nvidia-cuda-runtime-cu12==12.8.90 'cuda-python<13' transformers==4.57.1 \
  'datasets<4.5' 'huggingface_hub<1' 'packaging<26' 'fastapi<0.125'
uv pip install --python "$HSL/dry/bin/python" --no-deps \
  'https://github.com/Dao-AILab/flash-attention/releases/download/v2.8.3/flash_attn-2.8.3+cu12torch2.8cxx11abiTRUE-cp311-cp311-linux_x86_64.whl'
