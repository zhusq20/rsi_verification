"""Supervise two four-GPU groups, including already running torchrun jobs."""

import fcntl
import json
import os
import shutil
import subprocess
import time
from pathlib import Path

from plan import EVAL_STEPS, FORMATION_STEPS, JUDGE, OUT, SEED

HERE = Path(__file__).resolve().parent


def jobs():
    tasks = []

    def train(task, seed, arm, lane):
        key = f"{task}{seed}-{arm}"
        base = OUT / task / f"seed-{seed}"
        depends = {"R": "W", "P": "W"}.get(arm)
        prereq = [base / depends / "complete.json"] if depends else []
        tasks.append(
            (
                key,
                base / arm / "complete.json",
                prereq,
                ["bash", str(HERE / "launch.sh"), task, str(seed), arm],
                lane,
            )
        )

    def eval_job(task, seed, arm, step):
        base = OUT / task / f"seed-{seed}" / arm
        prereq = [base / "complete.json"] if step else []
        tasks.append(
            (
                f"{task}{seed}-{arm}-eval{step}",
                base / f"eval-{step}" / "complete.json",
                prereq,
                ["bash", str(HERE / "eval.sh"), task, str(seed), arm, str(step)],
                None,
            )
        )

    # Both lanes run paired training jobs. Leave repair and new seeds out.
    for task in ("math", "code"):
        for arm, lane in (("W", 0), ("T", 4), ("P", 0), ("R", 4)):
            train(task, SEED, arm, lane)
    for task in ("math", "code"):
        eval_job(task, SEED, "initial", 0)
        for step in (FORMATION_STEPS, *EVAL_STEPS[:-1]):
            for arm in "WPTR":
                eval_job(task, SEED, arm, step)
    return tasks


def can_start(job, active):
    key, _, prereq, _, _ = job
    if not all(p.exists() for p in prereq):
        return False
    # T waits for W's first batch. Do not launch T hours before its W.
    if key.endswith("-T"):
        leader = key[:-1] + "W"
        return (
            any(item[0][0] == leader for item in active.values())
            or (job[1].parent.parent / "W" / "step-1.json").exists()
        )
    return True


def existing(key):
    pidfile = OUT / f"{key}.pid"
    if not pidfile.exists():
        return
    pid = int(pidfile.read_text())
    try:
        cmd = (Path("/proc") / str(pid) / "cmdline").read_bytes()
    except FileNotFoundError:
        return
    if b"full_rl/train.py" in cmd or b"full_rl/eval.sh" in cmd:
        return pid


def run():
    lock = (OUT / "queue.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    (OUT / "queue.pid").write_text(str(os.getpid()))
    tasks = jobs()
    active = {}
    failed = []
    for job in tasks:
        key = job[0]
        pid = existing(key)
        if pid:
            lane = int((OUT / f"{key}.lane").read_text())
            assert lane not in active
            active[lane] = (job, pid, None)
    print("attached", [(lane, item[0][0], item[1]) for lane, item in active.items()])
    while True:
        for lane, (job, pid, proc) in list(active.items()):
            if (proc is None and not existing(job[0])) or (
                proc is not None and proc.poll() is not None
            ):
                del active[lane]
                if not job[1].exists():
                    failed.append(job[0])
                    print("FAILED", job[0], time.ctime())
                else:
                    print("DONE", job[0], time.ctime())
        pending = [
            j
            for j in tasks
            if not j[1].exists()
            and j[0] not in failed
            and j[0] not in [x[0][0] for x in active.values()]
        ]
        paused = (OUT / "pause").exists()
        free = shutil.disk_usage(OUT).free
        for lane in (0, 4):
            if lane in active or paused:
                continue
            ready = [
                j for j in pending if j[-1] in (lane, None) and can_start(j, active)
            ]
            if not ready or free < 95 * 10**9:
                continue
            job = ready[0]
            key, _, _, cmd, _ = job
            pending.remove(job)
            with (OUT / f"{key}.log").open("a") as log:
                proc = subprocess.Popen(
                    cmd + [str(lane)],
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    stdin=subprocess.DEVNULL,
                    start_new_session=True,
                )
            (OUT / f"{key}.lane").write_text(str(lane))
            (OUT / f"{key}.pid").write_text(str(proc.pid))
            active[lane] = (job, proc.pid, proc)
            print("START", key, lane, time.ctime(), proc.pid)
        status = dict(
            math_judge=JUDGE,
            seed=SEED,
            formation_steps=FORMATION_STEPS,
            total=len(tasks),
            time=time.strftime("%F %T"),
            active={lane: dict(job=x[0][0], pid=x[1]) for lane, x in active.items()},
            failed=failed,
            pending=[j[0] for j in pending],
            paused=paused,
            free_GB=round(free / 1e9, 1),
        )
        (OUT / "queue.tmp").write_text(json.dumps(status, indent=2))
        (OUT / "queue.tmp").replace(OUT / "queue.json")
        if not active and not paused:
            if pending or failed:
                raise RuntimeError("Check queue.json and job logs")
            break
        time.sleep(10)


if __name__ == "__main__":
    run()
