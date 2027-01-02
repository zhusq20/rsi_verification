"""Evaluate completed policies on this node using only the allocated GPU list."""

import fcntl
import os
import subprocess
import sys
import time
from collections import Counter
from design import OUT, WORK, STEPS, ARMS, CHECKS, read, save
from probes import score_path
from metrics import MODELS
from evaluate import tasks


def free_gpus():
    vals = subprocess.check_output(
        [
            "nvidia-smi",
            "--query-gpu=index,memory.used",
            "--format=csv,noheader,nounits",
        ],
        text=True,
    )
    return {
        int(idx)
        for idx, memory in (line.split(",") for line in vals.splitlines())
        if int(memory) <= 512
    }


def start(gpu, name, cmd, slime=False):
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu))
    if slime:
        env["LD_LIBRARY_PATH"] = "/lib64"
    with (OUT / f"{name}-{gpu}.log").open("a") as log:
        p = subprocess.Popen(
            [env["SLIME_PY"] if slime else sys.executable, "-u", *cmd],
            env=env,
            stdout=log,
            stderr=subprocess.STDOUT,
        )
    print(time.ctime(), name, gpu, p.pid, cmd, flush=True)
    return p


def watch(gpus):
    lockfile = WORK / OUT.name / "follow.lock"
    lockfile.parent.mkdir(exist_ok=True, parents=True)
    guard = lockfile.open("a")
    fcntl.flock(guard, fcntl.LOCK_EX | fcntl.LOCK_NB)
    active = {}
    failures = Counter()
    size = len(list(tasks()))
    while True:
        for gpu, (name, p) in list(active.items()):
            if p.poll() is not None:
                print(time.ctime(), name, gpu, p.returncode, flush=True)
                if p.returncode:
                    failures[name] += 1
                del active[gpu]
        progress = {m: len(list((OUT / m).glob("answers-*.jsonl"))) for m in MODELS}
        stats = {
            a: read(OUT / a / "progress.json")["step"]
            if (OUT / a / "progress.json").exists()
            else 0
            for a in ARMS
        }
        audits = {a: len(list((OUT / a).glob("audit-*.json"))) for a in ARMS}
        jobs = [("base", 0)] + [
            (a, n)
            for n in CHECKS
            for a in ARMS
            if (OUT / a / f"model-{n}.json").exists()
        ]
        counts = Counter(x for x, p in active.values())
        pending = [f"{a}-{n}" for a, n in jobs if not score_path(a, n).exists()]
        pending_eval = [
            a
            for a in ARMS
            if (OUT / a / "complete.json").exists() and progress[a] < size
        ]
        save(
            OUT / "status.json",
            dict(
                time=time.ctime(),
                steps=stats,
                audits=audits,
                eval_chunks=progress,
                chunks_per_model=size,
                scored=len(jobs) - len(pending),
                running={i: [name, p.pid] for i, (name, p) in active.items()},
                failures=failures,
            ),
        )
        if min(progress.values()) == size and not (OUT / "results.json").exists():
            subprocess.run([sys.executable, "metrics.py"], check=True)
        if len(jobs) == 21 and not pending and not (OUT / "probe-means.csv").exists():
            subprocess.run([sys.executable, "probes.py", "report"], check=True)
        if (
            (OUT / "results.json").exists()
            and (OUT / "probe-means.csv").exists()
            and min(audits.values()) == STEPS
            and not active
        ):
            subprocess.run([sys.executable, "trajectory.py"], check=True)
            print(time.ctime(), "Finished", flush=True)
            return
        if progress["base"] == size and (pending or pending_eval):
            for gpu in sorted((free_gpus() & gpus) - set(active)):
                if pending and not counts["probes"] and failures["probes"] < 2:
                    name = "probes"
                    p = start(gpu, name, ["probes.py", *pending])
                else:
                    # Share remaining blocks, locking each until its grade is written.
                    choices = [
                        a
                        for a in pending_eval
                        if failures[a] < 2
                        and (
                            not counts[a]
                            or (counts[a] < 3 and size - progress[a] > 10 * counts[a])
                        )
                    ]
                    if not choices:
                        break
                    name = max(
                        choices, key=lambda a: (size - progress[a]) / (1 + counts[a])
                    )
                    p = start(gpu, name, ["evaluate.py", name, str(gpu), "0"], True)
                active[gpu] = (name, p)
                counts[name] += 1
        if any(n >= 2 for n in failures.values()) and not active:
            raise RuntimeError(failures)
        time.sleep(20)


if __name__ == "__main__":
    watch(set(map(int, sys.argv[1:])))
