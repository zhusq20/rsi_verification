#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
source experiments/verified_group/env.sh
"$JUDGE_PY" -B -m study
"$JUDGE_PY" -B - <<'PY'
import fcntl,subprocess,time
from study import CPU,CACHE,RUN,read
with (CACHE/"launch.lock").open("a") as launch:
    fcntl.flock(launch,fcntl.LOCK_EX)
    with (CACHE/"dispatch.lock").open("a") as probe:
        try:
            fcntl.flock(probe,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:
            print("dispatcher already active",RUN)
            raise SystemExit
    if (RUN/"RESULTS_zh.md").exists():
        print("already completed",RUN)
        raise SystemExit
    subprocess.run([CPU,"-B","-m","prefix"],check=True)
    with (RUN/"dispatch.log").open("a") as log:
        p=subprocess.Popen([CPU,"-u","-m","dispatch"],stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
    for _ in range(60):
        if (RUN/"queue.json").exists() and read(RUN/"queue.json")["pid"]==p.pid:
            print("dispatcher",p.pid,RUN)
            break
        if p.poll() is not None:
            raise RuntimeError(f"dispatcher exited {p.returncode}, see {RUN}/dispatch.log")
        time.sleep(0.5)
    else:
        raise TimeoutError("queue not ready")
PY
