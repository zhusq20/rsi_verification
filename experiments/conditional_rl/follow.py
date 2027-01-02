"""Schedule paired held-out evaluation as checkpoints become available. Use at most four physical GPUs."""

import fcntl
import os
import subprocess
import time
from collections import Counter
from game import OUT, CHECKS, read, save


def main():
    guard = (OUT / "eval.lock").open("a")
    fcntl.flock(guard, fcntl.LOCK_EX | fcntl.LOCK_NB)
    root = OUT / "C"
    status = OUT / "progress.json"
    pins = read(status)["devices"] if status.exists() else [0]
    jobs = {}
    failures = []
    while True:
        for gpu, (p, step) in list(jobs.items()):
            if p.poll() is not None:
                if p.returncode:
                    failures.append([gpu, step, p.returncode])
                del jobs[gpu]
        counts = {k: len(list((root / f"at-{k}").glob("eval-*.jsonl"))) for k in CHECKS}
        trained = (root / "complete.json").exists()
        ready = [
            k
            for k in CHECKS
            if (root / f"model-{k}.json").is_file()
            and (trained or k < max(CHECKS))
            and counts[k] < 58
        ]
        if ready and len(jobs) < (4 if trained else 3) and len(failures) < 3:
            mem = subprocess.check_output(
                [
                    "nvidia-smi",
                    "--query-gpu=memory.used",
                    "--format=csv,noheader,nounits",
                ],
                text=True,
                timeout=30,
            )
            idle = [
                i
                for i, m in enumerate(mem.splitlines())
                if (int(m) < 512 or (i == 0 and trained and int(m) < 20000))
                and i not in jobs
                and (trained or i != 0)
            ]
            busy = Counter(t for p, t in jobs.values())
            for gpu in sorted(idle, key=lambda i: i not in pins):
                if len(jobs) >= 4 or (gpu not in pins and len(pins) >= 4):
                    continue
                options = [k for k in reversed(ready) if 58 - counts[k] > 2 * busy[k]]
                if not options:
                    break
                k = min(options, key=lambda i: (busy[i], counts[i]))
                if gpu not in pins:
                    pins.append(gpu)
                with (OUT / f"eval-{k}-gpu{gpu}.log").open("a") as log:
                    p = subprocess.Popen(
                        [os.environ["SLIME_PY"], "-u", "-m", "checkpoint_eval", str(k)],
                        env={
                            **os.environ,
                            "CUDA_VISIBLE_DEVICES": str(gpu),
                            "LD_LIBRARY_PATH": "/lib64",
                        },
                        stdin=subprocess.DEVNULL,
                        stdout=log,
                        stderr=subprocess.STDOUT,
                    )
                jobs[gpu] = (p, k)
                busy[k] += 1
        assert len(pins) <= 4 and len(jobs) <= 4
        progress = (
            read(root / "progress.json")["step"]
            if (root / "progress.json").exists()
            else 0
        )
        data = dict(
            time=time.ctime(),
            devices=pins,
            train_step=progress,
            complete=trained,
            graded=counts,
            audits=len(list(root.glob("audit-*.json"))),
            evaluation={gpu: [p.pid, k] for gpu, (p, k) in jobs.items()},
            failures=failures,
        )
        save(status, data)
        print(data, flush=True)
        if not jobs and trained and min(counts.values()) == 58:
            return
        if not jobs and len(failures) >= 3:
            raise RuntimeError(failures)
        time.sleep(15)


if __name__ == "__main__":
    main()
