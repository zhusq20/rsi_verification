"""Schedule the original E/F comparison or a paired four-arm replication."""

import fcntl
import os
import shutil
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path
from design import OUT, WORK, STEPS, SEED, digest, read, save

HERE = Path(__file__).resolve().parent
SRC = HERE.parent / "partial_rl"


def free():
    try:
        data = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=index,memory.used,utilization.gpu",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            timeout=15,
        )
        return {
            int(i)
            for i, m, u in (s.split(",") for s in data.splitlines())
            if int(m) <= 512 and int(u) == 0
        }
    except (ValueError, subprocess.SubprocessError) as error:
        print(time.ctime(), error)
        return set()


def launch():
    plan = read(OUT / "plan.json")
    arms = "".join(plan["arms"])
    assert arms in ("EF", "ACEF") and plan["seed"] == SEED
    assert digest(OUT / "eligibility.json") == plan["eligibility"]
    if arms == "EF":
        assert (OUT / "replay.json").is_file()
    else:
        original = OUT.parent / "tied-01"
        assert digest(original / "plan.json") == plan["replicates"]
        assert read(original / "complete.json")["checked"]
    cache = Path("/dev/shm/rsi_partial") / OUT.name
    cache.mkdir(parents=True, exist_ok=True, mode=0o700)
    link = WORK / OUT.name
    if not link.is_symlink():
        link.symlink_to(cache, target_is_directory=True)
    assert link.resolve() == cache
    lock = (cache / "launch.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    active = {}
    failures = Counter()
    retry = {}
    last = set()

    def start(name, gpu, script, *args):
        env = dict(os.environ, CUDA_VISIBLE_DEVICES="" if gpu is None else str(gpu))
        py = sys.executable
        if gpu is not None:
            env["LD_LIBRARY_PATH"] = "/lib64"
            py = env["SLIME_PY"]
        with (OUT / f"{name}.log").open("a") as log:
            p = subprocess.Popen(
                [py, "-u", str(script), *args],
                env=env,
                stdout=log,
                stderr=subprocess.STDOUT,
                pass_fds=(lock.fileno(),),
            )
        active[name] = (gpu, p)
        print(time.ctime(), name, gpu, p.pid)

    def ready(name):
        return (
            name not in active
            and failures[name] < 3
            and time.time() >= retry.get(name, 0)
        )

    while True:
        for name, (_, p) in list(active.items()):
            if p.poll() is not None:
                print(time.ctime(), name, "exit", p.returncode)
                if p.returncode:
                    failures[name] += 1
                    retry[name] = time.time() + 90
                del active[name]
        stats = {}
        pending = []
        for a in arms:
            root = OUT / a
            step = root / "progress.json"
            n = read(step)["step"] if step.exists() else 0
            done = (root / "complete.json").is_file()
            audited = len(list(root.glob("audit-*.json")))
            scored = len(list(root.glob("answers-*.jsonl")))
            stats[a] = dict(steps=n, audits=audited, graded=scored, trained=done)
            if (
                n
                and audited < STEPS
                and failures["train-" + a] < 3
                and ready("audit-" + a)
            ):
                start("audit-" + a, None, SRC / "audit.py", a)
            if not done:
                pending.append(("train-" + a, SRC / "run.py", a))
            elif scored < 119 and "train-" + a not in active:
                pending.append(("eval-" + a, SRC / "evaluate.py", a, "0", "1"))
        pending.sort(key=lambda job: job[0].startswith("eval"))
        busy = {g for g, _ in active.values() if g is not None}
        now = free() if pending and len(busy) < 2 else set()
        available = sorted((last & now) - busy)
        last = now
        space = shutil.disk_usage(cache).free // 2**30
        for name, script, *args in pending:
            if not available or len(busy) >= 2:
                break
            if name.startswith("train-"):
                # New runs keep one ~20 GiB state per active trainer. The lock in
                # run.py bounds simultaneous atomic replacement to one extra state.
                if plan.get("transient_cache"):
                    trainers = [k[-1] for k in active if k.startswith("train-")]
                    unsaved = sum(
                        not (cache / a / "state.pt").exists() for a in trainers
                    )
                    required = 48 + 20 * unsaved
                else:
                    required = 64
                if space < required:
                    continue
            if ready(name):
                gpu = available.pop(0)
                start(name, gpu, script, *args)
                busy.add(gpu)
        finished = all(
            s["trained"] and s["graded"] == 119 and s["audits"] == STEPS
            for s in stats.values()
        )
        complete = (OUT / "complete.json").exists()
        if finished and not active and not complete and ready("report"):
            start("report", None, HERE / "report.py")
        blocked = [k for k, v in failures.items() if v >= 3]
        save(
            OUT / "status.json",
            dict(
                time=time.ctime(),
                seed=SEED,
                arms=stats,
                pid=os.getpid(),
                running={k: dict(gpu=g, pid=p.pid) for k, (g, p) in active.items()},
                pending=[name for name, *_ in pending if name not in active],
                failures=failures,
                blocked=blocked,
                scratch_free_GiB=space,
                complete=complete,
            ),
        )
        if not active and (
            complete or (blocked and not any(failures[k] < 3 for k, *_ in pending))
        ):
            return 0 if complete else 1
        time.sleep(15)


if __name__ == "__main__":
    sys.exit(launch())
