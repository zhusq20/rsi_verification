#!/usr/bin/env bash
# One four- or eight-GPU allocation, one training seed, five concurrent arms.
set -euo pipefail
source experiments/tango/env.sh
root=${1:?Pass a study directory}
run="$root/seed-42"
mkdir -p "$root"
exec 9>>"$root/study.lock"
case "${2:-}" in
    --finish)
        # A running trainer keeps the study lock until all workers have exited.
        flock -x 9
        ;;
    "") flock -n 9 || { echo "Study already running" >&2; exit 1; } ;;
    *) echo "Expected a study directory and optional --finish" >&2; exit 2 ;;
esac
echo "$BASHPID" > "$root/study.pid"
echo running > "$root/state"
trap 'echo "exit $?" > "$root/state"' EXIT
args=()
if [[ -n "${FIXED_GGUF:-}" ]]; then args+=(--gguf "$FIXED_GGUF"); fi
echo "Seed 42, $(date -u +%FT%TZ)"
if [[ -d "$run" ]]; then
    python -c 'import json,sys
c = json.load(open(sys.argv[1]))
assert c["seed"] == 42 and c["dataset"]["repo"] == "PRIME-RL/Eurus-2-RL-Data"' "$run/design.json"
fi
if [[ "${2:-}" == --finish ]]; then
    for arm in baseline fp5 fp10 fn5 fn10; do
        [[ -f "$run/$arm/complete.json" ]] || { echo "Incomplete training in $arm" >&2; exit 1; }
    done
elif [[ ! -d "$run" ]]; then
    python experiments/tango/fixed_run.py "$run" --seed 42 "${args[@]}"
elif [[ ! -f "$run/analysis/checks.json" ]]; then
    python experiments/tango/fixed_run.py "$run" --resume "${args[@]}"
fi
if [[ ! -f "$run/analysis/checks.json" ]]; then
    python experiments/tango/fixed_check.py "$run" "$run/analysis/checks.json"
fi
python experiments/tango/fixed_analysis.py "$run" "$run/analysis" --complete
python experiments/tango/fixed_summary.py "$root" --complete
