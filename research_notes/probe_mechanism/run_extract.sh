#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
export CUDA_VISIBLE_DEVICES="${1:?specify one idle GPU index}" OMP_NUM_THREADS=3 RAYON_NUM_THREADS=3 HF_HUB_OFFLINE=1
exec "${PROBE_PY:-/tmp/rsi_partial/hsl/dry/bin/python}" -Bu extract.py
