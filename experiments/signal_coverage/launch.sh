#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
source experiments/signal_coverage/env.sh
"$JUDGE_PY" -B -m study
"$JUDGE_PY" -B -m prefix
"$JUDGE_PY" -B - <<'PY'
import subprocess,time
from study import CPU,RUN,read,verify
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
with (RUN/"progress.log").open("a") as log:
    worker=subprocess.Popen([CPU,"-u","-m","progress"],stdin=subprocess.DEVNULL,
                      stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
print("dispatch",p.pid,"progress",worker.pid,RUN)
PY
