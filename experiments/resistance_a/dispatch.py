"""Use only excess capacity. Keep the normal guard and lock on every assigned GPU."""

import os
import shutil
import sys
import time

from experiments.hidden_confirm import dispatch as base
from study import CACHE, HERE, JOBS, P0, RUN, read

IDLE_SECONDS = 10
original_start = base.start
started = {}


def allowed(gpu, busy, p0_jobs, space):
    if p0_jobs is None:
        return busy < 2
    occupied = {
        j["gpu"] for j in p0_jobs if j["status"] in ("loading", "running", "dev")
    }
    return (
        not busy
        and len(occupied) == 2
        and gpu not in occupied | {5, 7}
        and space >= 120 * 2**30
        and not any(j["status"] == "error" for j in p0_jobs)
    )


def p0_state():
    if (P0 / "RESULTS_zh.md").exists():
        return None
    path = P0 / "queue.json"
    try:
        if time.time() - path.stat().st_mtime > 45:
            return []
        queue = read(path)
        os.kill(queue["pid"], 0)
        return queue["jobs"]
    except (OSError, ValueError, KeyError):
        return []


def start(job, gpu):
    for key in list(started):
        if started[key].poll() is not None:
            del started[key]
    if not allowed(gpu, len(started), p0_state(), shutil.disk_usage(CACHE).free):
        return
    p = original_start(job, gpu)
    if p is not None:
        started[job] = p
    return p


if __name__ == "__main__":
    assert base.RUN == RUN and base.HERE == HERE
    if len(sys.argv) > 1:
        assert sys.argv[1] == "guard"
        sys.exit(base.run_guard(int(sys.argv[2]), *sys.argv[3:]))
    base.JOBS = JOBS
    base.start = start
    base.main(idle_seconds=IDLE_SECONDS)
