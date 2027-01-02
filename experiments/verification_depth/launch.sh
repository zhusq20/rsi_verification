#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
source experiments/verification_depth/env.sh
"$JUDGE_PY" -B -m study
"$JUDGE_PY" -B - <<'PY'
import os,subprocess,time
from pathlib import Path
from study import RUN,CPU,read,verify
assert Path(os.environ["CONFIRM_RUN"])==RUN
verify()
with (RUN/"dispatch.log").open("a") as log:
    p=subprocess.Popen([CPU,"-u","-m","schedule_depth"],stdin=subprocess.DEVNULL,
                       stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
for _ in range(60):
    if p.poll() is not None:
        raise RuntimeError(f"dispatcher exited {p.returncode}, see {RUN}/dispatch.log")
    if (RUN/"queue.json").exists() and read(RUN/"queue.json")["pid"]==p.pid and (RUN/"PROGRESS_zh.md").exists():
        break
    time.sleep(0.5)
else:
    raise TimeoutError("dispatcher has not written queue.json")
print("dispatch",p.pid,RUN/"dispatch.log")
PY
