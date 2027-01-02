#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
case "$#" in
    0)
        source experiments/hidden_confirm/from_zero/env.sh
        "$JUDGE_PY" -B -m study
        ;;
    1)
        [[ "$1" == --continuation ]]
        source experiments/hidden_confirm/env.sh
        [[ -s "$PWD/runs/full_rl/hidden-confirm-zero-01/RESULTS_zh.md" ]] || {
            echo "Waiting for the step-zero primary study." >&2
            exit 1
        }
        if [[ ! -e /dev/shm/rsi_partial/hidden-confirm-01/trunk-42.pt || ! -e /dev/shm/rsi_partial/hidden-confirm-01/trunk-137.pt ]]; then
            "$JUDGE_PY" -B "$EX/study.py"
        fi
        ;;
    *) exit 2 ;;
esac
"$JUDGE_PY" -B - <<'PY'
import os,subprocess,time
from pathlib import Path
from study import RUN,CPU,verify,read
assert Path(os.environ["CONFIRM_RUN"])==RUN
verify()
with (RUN/"dispatch.log").open("a") as log:
    p=subprocess.Popen([CPU,"-u","-m","dispatch"],stdin=subprocess.DEVNULL,
                       stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
for _ in range(60):
    if p.poll() is not None:
        raise RuntimeError(f"dispatcher exited {p.returncode}, see {RUN}/dispatch.log")
    if (RUN/"queue.json").exists() and read(RUN/"queue.json")["pid"]==p.pid:
        break
    time.sleep(0.5)
else:
    raise TimeoutError("dispatcher has not written queue.json")
print("dispatch",p.pid,RUN/"dispatch.log")
PY
nohup setsid "$JUDGE_PY" -u -m progress </dev/null >>"$CONFIRM_RUN/progress.log" 2>&1 &
