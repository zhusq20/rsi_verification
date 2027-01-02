#!/usr/bin/env bash
# Idempotent resume on this host, given the frozen manifests and original environment.
set -eu
cd "$(dirname "$0")/../.."
source experiments/independent_eval/env.sh
nice -n 15 ionice -c3 "$JUDGE_PY" -B -m check42
nice -n 15 ionice -c3 "$JUDGE_PY" -B - <<'PY'
import shutil
from panel import *
for a in ARMS:
    dest=Path(os.environ['WORK'])/DEST.name/(a+'.pt')
    dest.parent.mkdir(mode=0o700,exist_ok=True)
    digest=read(PLAN)['models'][a]
    if not dest.exists():
        tmp=dest.with_suffix('.'+str(os.getpid())+'.tmp')
        shutil.copyfile(RUN/'42'/a/'model.pt',tmp)
        assert sha(tmp)==digest
        tmp.replace(dest)
    assert sha(dest)==digest
PY
for panel in primary extension; do
    root="$MAIN_RUN"
    if [ "$panel" = extension ]; then root="$EVAL_RUN"; fi
    if [ ! -s "$root/RESULTS_zh.md" ]; then
        nohup setsid flock -n "$root/grade.lock" env INDEPENDENT_PANEL="$panel" nice -n 12 ionice -c3 "$JUDGE_PY" -u -B -m grade42 </dev/null >>"$root/grade.log" 2>&1 &
    fi
done
if [ ! -s "$MAIN_RUN/RESULTS_zh.md" ] || [ ! -s "$EVAL_RUN/RESULTS_zh.md" ]; then
    nohup setsid flock -n "$MAIN_RUN/cpu.lock" bash "$EVAL_DIR/cpu_queue.sh" </dev/null >>"$MAIN_RUN/cpu_queue.log" 2>&1 &
    nohup setsid flock -n "$MAIN_RUN/spare.lock" nice -n 10 ionice -c3 "$JUDGE_PY" -u -B -m spare </dev/null >>"$MAIN_RUN/spare.log" 2>&1 &
fi
