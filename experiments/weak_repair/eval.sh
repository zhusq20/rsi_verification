#!/bin/bash
set -euo pipefail
source "$(dirname "$0")/env.sh"
cd experiments/weak_repair
arm=$1
gpu=$2
export LD_LIBRARY_PATH=/lib64 CUDA_VISIBLE_DEVICES=$gpu
exec "$SLIME_PY" -u eval_repair.py "$arm"
