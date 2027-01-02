#!/bin/bash
set -eu
cd "$(dirname "$0")/../.."
source experiments/independent_eval/env.sh
for panel in primary extension; do
    root="$MAIN_RUN"
    if [ "$panel" = extension ]; then root="$EVAL_RUN"; fi
    INDEPENDENT_PANEL="$panel" bash "$EVAL_DIR/cpu.sh" >>"$root/cpu.log" 2>&1
done
