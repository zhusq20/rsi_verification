"""Resume complete batches and dispatch only to GPUs idle at two successive polls."""

import fcntl
import os
import subprocess
import time
from collections import Counter

from design import OUT, WORK, read, digest, save
from tied_rl.launch import free
from protocol import HERE, JOBS, DRAWS, frozen, tasks


def run():
    lock = (WORK / f"{OUT.name}.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    qs = frozen()
    plan = digest(OUT / "plan.json")
    pre = read(OUT / "preflight.json")
    assert pre["plan"] == plan and pre["judge"] and set(pre["hashes"]) == set(JOBS)
    total = len(list(tasks(qs)))
    active = {}
    failures = Counter()
    previous = set()
    retry = {}
    while True:
        for key, (gpu, p) in list(active.items()):
            if p.poll() is None:
                continue
            print(time.ctime(), key, "exit", p.returncode)
            if p.returncode or not (OUT / key / "done.json").exists():
                failures[key] += 1
                retry[key] = time.time() + 90
            del active[key]
        counts = {k: len(list((OUT / k).glob("answers-*.jsonl"))) for k in JOBS}
        pending = []
        for key in JOBS:
            path = OUT / key / "done.json"
            if path.exists():
                assert read(path)["plan"] == plan and counts[key] == total
            elif key not in active:
                pending.append(key)
        busy = {g for g, _ in active.values()}
        idle = free() if pending and len(busy) < 2 else set()
        available = sorted((previous & idle) - busy)
        previous = idle
        for key in pending:
            if not available or len(active) >= 2:
                break
            if failures[key] >= 3 or time.time() < retry.get(key, 0):
                continue
            gpu = available.pop(0)
            env = dict(
                os.environ, CUDA_VISIBLE_DEVICES=str(gpu), LD_LIBRARY_PATH="/lib64"
            )
            with (OUT / f"{key}.log").open("a") as log:
                p = subprocess.Popen(
                    [env["SLIME_PY"], "-u", str(HERE / "worker.py"), key],
                    env=env,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    pass_fds=(lock.fileno(),),
                )
            active[key] = (gpu, p)
            print(time.ctime(), key, "gpu", gpu, "pid", p.pid)
        blocked = [k for k in pending if failures[k] >= 3]
        status = dict(
            time=time.ctime(),
            pid=os.getpid(),
            plan=plan,
            questions=len(qs),
            programs=len(qs) * DRAWS * len(JOBS),
            batches_per_model=total,
            graded_batches=counts,
            failures=dict(failures),
            blocked=blocked,
            running={k: dict(gpu=g, pid=p.pid) for k, (g, p) in active.items()},
            pending=[k for k in pending if k not in active],
            stage="evaluating" if active else "waiting_for_gpu",
        )
        if not active and not pending:
            from summarize import report

            save(OUT / "status.json", dict(status, stage="reporting"))
            try:
                report()
            except Exception:
                save(OUT / "status.json", dict(status, stage="report_failed"))
                raise
            save(OUT / "status.json", dict(status, stage="complete"))
            return
        if not active and len(blocked) == len(pending):
            save(OUT / "status.json", dict(status, stage="blocked"))
            raise RuntimeError(blocked)
        save(OUT / "status.json", status)
        time.sleep(15)


if __name__ == "__main__":
    run()
