#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
source experiments/resistance_a/env.sh
export PYTHONDONTWRITEBYTECODE=1
nice -n 15 ionice -c 3 "$JUDGE_PY" -B -m baseline
nice -n 15 ionice -c 3 "$JUDGE_PY" -B -m study
nice -n 15 ionice -c 3 "$JUDGE_PY" -B -m baseline_pairs
nice -n 15 ionice -c 3 "$JUDGE_PY" -B - <<'PY'
import fcntl, subprocess, time
from study import CACHE, CPU, RUN, read, verify
verify()
if (RUN/"RESULTS_zh.md").exists():
    print("Completed", RUN)
    exit()
with (CACHE / "dispatch.lock").open("a") as lock:
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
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
with (RUN/"progress.log").open("a") as log:
    worker=subprocess.Popen([CPU,"-u","-m","progress",str(p.pid)],stdin=subprocess.DEVNULL,
                      stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
print("dispatch",p.pid,"progress",worker.pid,RUN)
PY
