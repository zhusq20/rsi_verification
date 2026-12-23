#!/usr/bin/env bash
# Run from the repo root in the Tango environment, with two visible GPUs.
set -euo pipefail
source experiments/tango/env.sh
out=${1:?provide a fresh run path}
[[ ! -e $out && ! -e $out.exit && ! -e $out.pid ]] || exit 2
echo "$$" > "$out.pid"
trap 'echo "$?" > "$out.exit"' EXIT
python experiments/tango/local.py --output "$out" --batch 16 --steps 8 \
    --eval-size 64 --max-sequences 64 --limit 1536 --memory-fraction 0.6 \
    --lr 1e-4 --answers 4 --votes 4 --seed 42 --keep-history
python experiments/tango/check.py "$out"
python experiments/tango/reload_check.py "$out"
