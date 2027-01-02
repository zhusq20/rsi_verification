"""Two guarded GPU workers and up to two isolated CPU grading services."""

import fcntl
import os
import subprocess
import sys
import time
import uuid

from fresh import CHUNKS, JOBS, OUT, HERE, folder, manifest, write
from gpu_worker import supervised
from idle_run import devices, vacant
from study import CACHE, CPU

SELF = str(HERE / "run.py")
WORKER = str(HERE / "fresh.py")


def lockfile(gpu):
    return CACHE.parent / f"replay-gpu-{gpu}.lock"


def guard(fd, seed, arm):
    gpu = int(os.environ["CUDA_VISIBLE_DEVICES"])
    assert os.path.samefile(lockfile(gpu), f"/proc/self/fd/{fd}")
    fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    return supervised(
        [os.environ["SLIME_PY"], "-u", WORKER, "generate", seed, arm],
        devices,
        gpu,
        os.environ["REPLAY_GPU_RUN"],
        -1,
    )


def start_gpu(job, gpu):
    with lockfile(gpu).open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return
        if not vacant(devices()[gpu]):
            return
        fd = lock.fileno()
        env = dict(
            os.environ, CUDA_VISIBLE_DEVICES=str(gpu), REPLAY_GPU_RUN=uuid.uuid4().hex
        )
        with (folder(*job) / "generate.log").open("a") as log:
            return subprocess.Popen(
                [CPU, "-u", SELF, str(fd), *map(str, job)],
                pass_fds=(fd,),
                start_new_session=True,
                env=env,
                stdout=log,
                stderr=subprocess.STDOUT,
            )


def queue():
    OUT.mkdir(exist_ok=True)
    write(OUT / "plan.json", manifest(), frozen=True)
    jobs = {j: folder(*j) for j in JOBS}
    for root in jobs.values():
        root.mkdir(exist_ok=True, parents=True)
    active, scoring, idle, errors = {}, {}, {}, {}
    print(time.ctime(), "RUN", os.getpid(), flush=True)
    while True:
        for work in (active, scoring):
            for j, (card, proc) in list(work.items()):
                rc = proc.poll()
                if rc is None:
                    continue
                print(time.ctime(), "EXIT", j, card, rc, flush=True)
                del work[j]
                if rc and (card == "cpu" or rc not in (75, -9)):
                    errors[j] = rc
        try:
            inv = devices()
        except (OSError, subprocess.SubprocessError):
            inv = {}
        now = time.monotonic()
        idle = {
            g: idle.get(g, now)
            for g, c in inv.items()
            if vacant(c) and g not in {x[0] for x in active.values()}
        }
        state = []
        for j, root in jobs.items():
            generated = (root / "generated.json").exists()
            draws = sum(
                min(8, 93 - i) * 16 for i in CHUNKS if (root / f"dev-{i}.json").exists()
            )
            scored = sum(
                min(8, 93 - i) * 16
                for i in CHUNKS
                if (root / f"strict-{i}.json").exists()
            )
            if j not in errors:
                if j not in active and not generated and len(active) < 2:
                    for g, since in list(idle.items()):
                        if now - since < 10:
                            continue
                        p = start_gpu(j, g)
                        del idle[g]
                        if p:
                            active[j] = g, p
                            print(time.ctime(), "START", j, g, p.pid, flush=True)
                            break
                if draws > scored and len(scoring) < 2 and j not in scoring:
                    with (root / "score.log").open("a") as log:
                        p = subprocess.Popen(
                            [CPU, "-u", WORKER, "score", *map(str, j)],
                            stdout=log,
                            stderr=subprocess.STDOUT,
                        )
                    scoring[j] = "cpu", p
            state.append(
                dict(
                    seed=j[0],
                    arm=j[1],
                    generated=draws,
                    scored=scored,
                    gpu=active[j][0] if j in active else None,
                    grading=j in scoring,
                    error=errors.get(j),
                    done=generated
                    and scored == 1488
                    and j not in active
                    and j not in scoring,
                )
            )
        write(OUT / "queue.json", dict(pid=os.getpid(), at=time.ctime(), jobs=state))
        if not active and not scoring and all(x["done"] or x["error"] for x in state):
            if errors:
                raise RuntimeError(errors)
            print(time.ctime(), "ALL SCORED", flush=True)
            return
        time.sleep(5)


if __name__ == "__main__":
    if len(sys.argv) > 1:
        sys.exit(guard(int(sys.argv[1]), *sys.argv[2:]))
    with (CACHE.parent / "verified-group-4096-01.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        queue()
