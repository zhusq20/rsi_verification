"""Supervise only this experiment. Dispatch one worker per otherwise idle GPU."""

from collections import Counter
import fcntl
import os
from pathlib import Path
import shutil
import subprocess
import time
from protocol import OUT, CACHE, ARMS, CHECKS, HERE, read, save


def idle():
    try:
        raw = subprocess.check_output(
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
            for i, m, u in (line.split(",") for line in raw.splitlines())
            if int(m) <= 512 and int(u) == 0
        }
    except (subprocess.SubprocessError, ValueError):
        return set()


def attached(name):
    file = OUT / (name + ".pid")
    if not file.exists():
        return None
    pid = int(file.read_text())
    try:
        cmd = Path(f"/proc/{pid}/cmdline").read_bytes().split(b"\0")
        if any(
            x.endswith(b"continue_rl.py") or x.endswith(b"evaluate_p0.py") for x in cmd
        ):
            gpu = next(
                v
                for v in Path(f"/proc/{pid}/environ").read_bytes().split(b"\0")
                if v.startswith(b"CUDA_VISIBLE_DEVICES=")
            )
            return int(gpu.split(b"=")[1]), pid
    except (OSError, StopIteration, ValueError):
        pass
    return None


def main():
    lock = (CACHE / "queue.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    assert read(OUT / "plan.json") == read(HERE / "plan.json")
    (OUT / "queue.pid").write_text(str(os.getpid()))
    jobs = {a: ("continue_rl.py", [a], OUT / a / "complete.json") for a in ARMS}
    for s in reversed(CHECKS):
        for a in ARMS:
            jobs[f"eval-{a}-{s}"] = (
                "evaluate_p0.py",
                [a, str(s)],
                OUT / "evaluation" / f"{a}-{s}" / "summary.json",
            )
    procs = {}
    failures = Counter()
    retry = {}
    last = set()
    while True:
        for name, p in list(procs.items()):
            if p.poll() is not None:
                print(time.ctime(), name, "exit", p.returncode)
                if p.returncode or not jobs[name][2].exists():
                    failures[name] += 1
                    retry[name] = time.time() + 75
                del procs[name]
        live = {n: t for n in jobs if (t := attached(n))}
        busy = {g for g, _ in live.values()}
        now = idle()
        free = sorted((now & last) - busy)
        last = now
        for name, (script, args, dest) in jobs.items():
            if (
                dest.exists()
                or name in live
                or name in procs
                or failures[name] >= 3
                or time.time() < retry.get(name, 0)
            ):
                continue
            if not free or len(busy) >= 4:
                break
            if name in ARMS:
                if name != "A" and not (OUT / "shared-201.jsonl").exists():
                    continue
                if shutil.disk_usage(CACHE).free < 40 * 2**30:
                    continue
            elif not (OUT / args[0] / f"verified-{args[1]}.json").exists():
                continue
            if not (HERE / script).is_file():
                continue
            gpu = free.pop(0)
            env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu))
            exe = (
                env["SLIME_PY"]
                if name in ARMS
                else str(Path(env["WORK"]) / "env/bin/python")
            )
            with (OUT / (name + ".log")).open("a") as log:
                proc = subprocess.Popen(
                    [exe, "-u", str(HERE / script), *args],
                    env=env,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                )
            print(time.ctime(), name, "gpu", gpu, "pid", proc.pid)
            (OUT / (name + ".pid")).write_text(str(proc.pid))
            procs[name] = proc
            busy.add(gpu)
            live[name] = (gpu, proc.pid)
        steps = {
            a: read(OUT / a / "progress.json")["step"]
            if (OUT / a / "progress.json").exists()
            else 200
            for a in ARMS
        }
        done = [n for n, (_, _, dest) in jobs.items() if dest.exists()]
        save(
            OUT / "status.json",
            dict(
                updated=time.strftime("%F %T %Z"),
                steps=steps,
                active=live,
                done=done,
                failures=dict(failures),
            ),
        )
        if len(done) == len(jobs) and not procs:
            subprocess.run(
                ["/opt/conda/bin/python", str(HERE / "report.py")], check=True
            )
            print(time.ctime(), "Evaluation ready for review")
            return
        if not live and any(v >= 3 for v in failures.values()):
            print("Blocked, inspect logs", failures)
            return
        time.sleep(12)


if __name__ == "__main__":
    main()
