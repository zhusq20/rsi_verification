"""Single owner for up to four physical GPU slots, including evaluation and restarts."""

import fcntl
import os
from pathlib import Path
import time
import subprocess
from collections import Counter
from game import ARMS, OUT, STEPS, read, save

HERE = Path(__file__).resolve().parent


def live(pid):
    try:
        return any(
            s in Path(f"/proc/{pid}/cmdline").read_bytes()
            for s in [b"train_game.py", b"eval_game.py"]
        )
    except OSError:
        return False


def main():
    lock = (OUT / "queue.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    workers = {}
    handles = {}
    for job in OUT.glob("job-*.json"):
        spec = read(job)
        if live(spec["pid"]):
            workers[spec["gpu"]] = spec
    errors = []
    retries = Counter()
    while True:
        conf = read(OUT / "devices.json")
        allowed = conf["allowed"]
        limit = conf["limit"]
        assert 1 <= limit <= 4
        pinned = read(OUT / "pinned.json") if (OUT / "pinned.json").exists() else []
        for gpu, job in list(workers.items()):
            pid = job["pid"]
            if pid in handles:
                rc = handles[pid].poll()
                if rc is None:
                    continue
            elif live(pid):
                continue
            else:
                rc = 0
            if rc:
                errors.append([job["name"], rc, time.ctime()])
                retries[job["name"]] += 1
            del workers[gpu]
        steps = {
            a: read(OUT / a / "progress.json")["step"]
            if (OUT / a / "progress.json").exists()
            else 96
            if a in "PR"
            else 0
            for a in ARMS
        }
        complete = [a for a in ARMS if (OUT / a / "complete.json").is_file()]
        counts = {
            f"{a}-{n}": len(list((OUT / a / f"at-{n}").glob("eval-*.jsonl")))
            for a in ARMS
            for n in (96, STEPS)
            if n == STEPS or a not in "PR"
        }
        busy = Counter(x["name"] for x in workers.values())
        todo = [
            (a, ["train_game.py", a])
            for a in ARMS
            if a not in complete and not busy[a] and retries[a] < 3
        ]
        if (HERE / "eval_game.py").is_file():
            for extra in range(2):
                for key, count in counts.items():
                    a, n = key.split("-")
                    if (
                        a in complete
                        and count < 58
                        and busy[key] == extra
                        and retries[key] < 3
                    ):
                        todo.append((key, ["eval_game.py", a, n]))
        if todo and len(workers) < limit:
            try:
                mem = subprocess.check_output(
                    [
                        "nvidia-smi",
                        "--query-gpu=memory.used",
                        "--format=csv,noheader,nounits",
                    ],
                    timeout=30,
                    text=True,
                )
                idle = [
                    i
                    for i, m in enumerate(mem.splitlines())
                    if int(m) < 512 and i in allowed and i not in workers
                ]
            except (ValueError, subprocess.SubprocessError) as err:
                print(err)
                idle = []
            for gpu in sorted(idle, key=lambda g: allowed.index(g)):
                if not todo or len(workers) >= limit:
                    break
                if gpu not in pinned:
                    if len(pinned) >= limit:
                        continue
                    pinned.append(gpu)
                    save(OUT / "pinned.json", pinned)
                name, cmd = todo.pop(0)
                env = {
                    **os.environ,
                    "CUDA_VISIBLE_DEVICES": str(gpu),
                    "LD_LIBRARY_PATH": "/lib64",
                }
                with (OUT / f"{name}-gpu{gpu}.log").open("a") as log:
                    p = subprocess.Popen(
                        [env["SLIME_PY"], "-u", *cmd],
                        cwd=HERE,
                        env=env,
                        stdin=subprocess.DEVNULL,
                        stdout=log,
                        stderr=subprocess.STDOUT,
                        start_new_session=True,
                    )
                handles[p.pid] = p
                workers[gpu] = dict(gpu=gpu, pid=p.pid, name=name)
                save(OUT / f"job-{gpu}.json", workers[gpu])
                print("started", time.ctime(), workers[gpu])
        st = dict(
            time=time.ctime(),
            steps=steps,
            completed=complete,
            eval_chunks=counts,
            workers=workers,
            failures=errors,
        )
        print(st, flush=True)
        save(OUT / "status.json", st)
        if not workers and len(complete) == len(ARMS) and set(counts.values()) == {58}:
            subprocess.run(
                [os.sys.executable, str(HERE / "results_game.py")], check=True
            )
            break
        time.sleep(20)


if __name__ == "__main__":
    main()
