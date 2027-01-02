"""Run only on empty devices. A guard releases our own session on any co-tenancy."""

import fcntl
import os
import subprocess
import sys
import time
import uuid
from pathlib import Path

from study import ARMS, CACHE, CPU, FIRST, HERE, RUN, SEEDS, read, verify, write
from idle_run import devices, vacant
from gpu_worker import supervised

JOBS = [(s, a) for pair in (ARMS[:2], ARMS[2:]) for s in SEEDS for a in pair]


def folder(job):
    return RUN / str(job[0]) / job[1]


def run_guard(fd, seed, arm):
    gpu = int(os.environ["CUDA_VISIBLE_DEVICES"])
    assert os.path.samefile(
        CACHE.parent / f"replay-gpu-{gpu}.lock", f"/proc/self/fd/{fd}"
    )
    fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    # Always perform the foreign-PID check in the wrapper itself.
    return supervised(
        [
            os.environ["SLIME_PY"],
            "-u",
            str(HERE / ("worker.py" if FIRST == 1 else "online.py")),
            seed,
            arm,
        ],
        devices,
        gpu,
        os.environ["REPLAY_GPU_RUN"],
        -1,
    )


def start(job, gpu):
    lock = (CACHE.parent / f"replay-gpu-{gpu}.lock").open("a")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        return
    if not vacant(devices()[gpu]):
        return
    root = folder(job)
    root.mkdir(parents=True, exist_ok=True)
    with (root / "train.log").open("a") as log:
        p = subprocess.Popen(
            [
                CPU,
                "-u",
                "-m",
                "dispatch",
                "guard",
                str(lock.fileno()),
                str(job[0]),
                job[1],
            ],
            env=dict(
                os.environ,
                CUDA_VISIBLE_DEVICES=str(gpu),
                REPLAY_GPU_RUN=uuid.uuid4().hex,
            ),
            pass_fds=(lock.fileno(),),
            stdin=subprocess.DEVNULL,
            stdout=log,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
    print(time.ctime(), "starting", job, gpu, p.pid, flush=True)
    return p


def main(*, idle_seconds=15):
    verify()
    assert RUN == Path(os.environ["CONFIRM_RUN"])
    if FIRST != 1:
        primary = RUN.with_name("hidden-confirm-zero-01")
        if (primary / "plan.json").exists() and not (
            primary / "RESULTS_zh.md"
        ).exists():
            raise RuntimeError(
                "Step-zero queue has priority. Continuations are deferred."
            )
    with (CACHE / "dispatch.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run_queue(idle_seconds)


def run_queue(idle_seconds):
    active = {}
    scoring = {}
    idle = {}
    failures = {}
    print(
        time.ctime(),
        "dispatcher",
        os.getpid(),
        f"idle_seconds={idle_seconds}",
        JOBS,
        flush=True,
    )
    while True:
        for work in (active, scoring):
            for job, (gpu, p) in list(work.items()):
                rc = p.poll()
                if rc is None:
                    continue
                del work[job]
                print(time.ctime(), "exit", job, gpu, rc, flush=True)
                if rc and rc not in (-9, 75):
                    failures[job] = rc
        try:
            cards = devices()
        except (OSError, subprocess.SubprocessError):
            cards = {}
        now = time.monotonic()
        idle = {
            g: idle.get(g, now)
            for g, v in cards.items()
            if vacant(v) and g not in {a[0] for a in active.values()}
        }
        for job in JOBS:
            root = folder(job)
            if (
                job in active
                or job in scoring
                or job in failures
                or (root / "result.json").exists()
            ):
                continue
            if (root / "generated.json").exists():
                if len(scoring) < 1:
                    with (root / "score.log").open("a") as log:
                        p = subprocess.Popen(
                            [CPU, "-u", "-m", "analyze", str(job[0]), job[1]],
                            stdin=subprocess.DEVNULL,
                            stdout=log,
                            stderr=subprocess.STDOUT,
                        )
                    scoring[job] = ("cpu", p)
                continue
            if (
                job[1] == "matched"
                and not (root.parent / "confirm4/trained.json").exists()
            ):
                continue
            if len(active) >= 2:
                continue
            for g, then in list(idle.items()):
                if now - then < idle_seconds:
                    continue
                p = start(job, g)
                idle.pop(g)
                if p is not None:
                    active[job] = (g, p)
                    break
        records = []
        for job in JOBS:
            root = folder(job)
            rec = dict(seed=job[0], arm=job[1], status="queued")
            if (root / "progress.json").exists():
                progress = read(root / "progress.json")
                rec.update(step=progress["step"], last_end=progress["end"])
            if (root / "result.json").exists():
                rec.update(status="complete")
            elif job in failures:
                rec.update(status="error", code=failures[job])
            elif job in scoring:
                rec.update(status="scoring")
            elif job in active:
                g, p = active[job]
                rec.update(
                    status="dev"
                    if (root / "trained.json").exists()
                    else "running"
                    if "step" in rec
                    else "loading",
                    gpu=g,
                    pid=p.pid,
                )
            records.append(rec)
        write(
            RUN / "queue.json",
            dict(
                pid=os.getpid(),
                time=time.ctime(),
                jobs=records,
                idle=list(idle),
                idle_seconds=idle_seconds,
            ),
        )
        if all(r["status"] == "complete" for r in records):
            subprocess.run([CPU, "-u", "-m", "analyze"], check=True)
            if FIRST == 1:
                assert (RUN / "RESULTS_zh.md").exists()
                print(
                    time.ctime(),
                    "primary complete; resuming deferred continuations",
                    flush=True,
                )
                subprocess.run(
                    ["bash", str(HERE.parent / "launch.sh"), "--continuation"],
                    check=True,
                )
            return
        if (
            not active
            and not scoring
            and failures
            and all(
                r["status"] in ("complete", "error")
                or (r["arm"] == "matched" and (r["seed"], "confirm4") in failures)
                for r in records
            )
        ):
            raise RuntimeError(failures)
        time.sleep(5)


if __name__ == "__main__":
    if len(sys.argv) > 1:
        assert sys.argv[1] == "guard"
        sys.exit(run_guard(int(sys.argv[2]), *sys.argv[3:]))
    main()
