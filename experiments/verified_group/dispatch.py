"""Run the four new jobs only, with the existing per-GPU lock and co-tenancy watchdog."""

import fcntl
import os
import subprocess
import sys
import time
from experiments.hidden_confirm.dispatch import (
    JOBS,
    folder,
    run_guard,
    start,
    devices,
    vacant,
)
from study import CACHE, CPU, RUN, read, verify, write
from progress import render


def queue():
    active = {}
    scoring = {}
    errors = {}
    idle = {}
    print(time.ctime(), "dispatcher", os.getpid(), JOBS, flush=True)
    while True:
        for work in (active, scoring):
            for job, (gpu, proc) in list(work.items()):
                code = proc.poll()
                if code is None:
                    continue
                del work[job]
                print(time.ctime(), "exit", job, gpu, code, flush=True)
                if code and (gpu == "cpu" or code not in (-9, 75)):
                    errors[job] = code
        try:
            cards = devices()
        except (OSError, subprocess.SubprocessError):
            cards = {}
        now = time.monotonic()
        idle = {
            i: idle.get(i, now)
            for i, c in cards.items()
            if vacant(c) and i not in {g for g, _ in active.values()}
        }
        for job in JOBS:
            root = folder(job)
            if (
                job in active
                or job in scoring
                or job in errors
                or (root / "result.json").exists()
            ):
                continue
            if (root / "generated.json").exists():
                if not scoring:
                    with (root / "score.log").open("a") as log:
                        proc = subprocess.Popen(
                            [CPU, "-u", "-m", "analyze", str(job[0]), job[1]],
                            stdin=subprocess.DEVNULL,
                            stdout=log,
                            stderr=subprocess.STDOUT,
                        )
                    scoring[job] = ("cpu", proc)
                continue
            if len(active) >= 2:
                continue
            for gpu, t in list(idle.items()):
                if now - t < 10:
                    continue
                try:
                    proc = start(job, gpu)
                except (KeyError, subprocess.SubprocessError):
                    proc = None
                del idle[gpu]
                if proc is not None:
                    active[job] = (gpu, proc)
                    break
        records = []
        for job in JOBS:
            root = folder(job)
            rec = dict(seed=job[0], arm=job[1], status="queued")
            if (root / "progress.json").exists():
                p = read(root / "progress.json")
                rec.update(step=p["step"], last_end=p["end"])
            if (root / "result.json").exists():
                rec.update(status="complete")
            elif job in errors:
                rec.update(status="error", code=errors[job])
            elif job in scoring:
                rec.update(status="scoring")
            elif job in active:
                gpu, proc = active[job]
                stage = (
                    "dev"
                    if (root / "trained.json").exists()
                    else "running"
                    if "step" in rec
                    else "loading"
                )
                rec.update(gpu=gpu, pid=proc.pid, status=stage)
            records.append(rec)
        state = dict(
            pid=os.getpid(),
            time=time.ctime(),
            jobs=records,
            idle=list(idle),
            cards_present=len(cards),
        )
        write(RUN / "queue.json", state)
        render(state)
        if all(r["status"] in ("complete", "error") for r in records):
            if errors:
                raise RuntimeError(errors)
            subprocess.run([CPU, "-u", "-m", "analyze"], check=True)
            render(state)
            return
        time.sleep(5)


if __name__ == "__main__":
    if len(sys.argv) > 1:
        assert sys.argv[1] == "guard"
        sys.exit(run_guard(int(sys.argv[2]), *sys.argv[3:]))
    with (CACHE / "dispatch.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        verify()
        assert len(JOBS) == 4 and all(
            (folder(j) / "batch-1.json").is_file() for j in JOBS
        )
        queue()
