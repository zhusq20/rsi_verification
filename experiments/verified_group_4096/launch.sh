#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
source experiments/verified_group/env.sh
dest="$PWD/runs/full_rl/verified-group-4096-01"
mkdir -p "$dest"
exec "$JUDGE_PY" -u experiments/verified_group_4096/run.py >>"$dest/dispatch.log" 2>&1
