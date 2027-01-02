"""Keep bounded numbers of evaluators on idle GPUs, then run the paired analysis."""

import subprocess
import sys
import time
from pathlib import Path
from protocol import OUT, ARMS, read, save

HERE = Path(__file__).resolve().parent
GPUS = range(8)


def alive(pid):
    p = Path(f"/proc/{pid}/cmdline")
    try:
        return b"eval_repair.py" in p.read_bytes()
    except OSError:
        return False


def main():
    failures = []
    workers = {}
    for a in "S" + ARMS:
        for g in GPUS:
            f = OUT / f"{a}-{g}.pid"
            if f.exists() and alive(int(f.read_text())):
                workers[g] = (a, int(f.read_text()))
    children = {}
    attempts = {a: 0 for a in "S" + ARMS}
    while True:
        for g, (a, pid) in list(workers.items()):
            if pid in children:
                code = children[pid].poll()
                if code is None:
                    continue
                if code != 0:
                    failures.append((a, g, code))
                    attempts[a] += 1
            elif alive(pid):
                continue
            del workers[g]
        counts = {a: len(list((OUT / a).glob("eval-*.jsonl"))) for a in "S" + ARMS}
        steps = {
            a: read(OUT / a / "progress.json")["step"]
            if (OUT / a / "progress.json").exists()
            else 0
            for a in ARMS
        }
        ready = [
            a
            for a in "S" + ARMS
            if (a == "S" or (OUT / a / "complete.json").exists())
            and counts[a] < 82
            and attempts[a] < 3
        ]
        if ready and any(sum(x == a for x, _ in workers.values()) < 2 for a in ready):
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
                for g, m in enumerate(mem.splitlines()):
                    if g in workers or int(m) > 512:
                        continue
                    order = sorted(
                        ready,
                        key=lambda a: (
                            sum(x == a for x, _ in workers.values()),
                            counts[a],
                        ),
                    )
                    a = order[0]
                    if sum(x == a for x, _ in workers.values()) >= 2:
                        break
                    with (OUT / f"{a}-{g}.log").open("a") as log:
                        p = subprocess.Popen(
                            ["bash", str(HERE / "eval.sh"), a, str(g)],
                            stdout=log,
                            stderr=subprocess.STDOUT,
                            stdin=subprocess.DEVNULL,
                            start_new_session=True,
                        )
                    (OUT / f"{a}-{g}.pid").write_text(str(p.pid))
                    children[p.pid] = p
                    workers[g] = (a, p.pid)
                    print(time.ctime(), a, g, p.pid, flush=True)
            except (subprocess.SubprocessError, ValueError) as exc:
                print(exc, flush=True)
        st = dict(
            time=time.ctime(),
            steps=steps,
            eval_chunks=counts,
            total_chunks=82,
            workers=workers,
            failures=failures,
        )
        save(OUT / "status.json", st)
        print(st, flush=True)
        if set(counts.values()) == {82} and not workers:
            subprocess.run([sys.executable, str(HERE / "report.py")], check=True)
            print(time.ctime(), "finished", flush=True)
            break
        time.sleep(20)


if __name__ == "__main__":
    main()
