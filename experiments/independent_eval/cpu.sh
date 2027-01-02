#!/bin/bash
set -eu
cd "$(dirname "$0")/../.."
source experiments/independent_eval/env.sh
exec nice -n 18 ionice -c3 taskset -c 24-39 env OMP_NUM_THREADS=16 MKL_NUM_THREADS=16 OMP_WAIT_POLICY=ACTIVE KMP_BLOCKTIME=1 "$SLIME_PY" -B -u -m generate42 cpu
