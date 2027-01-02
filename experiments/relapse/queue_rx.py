"""Finite, resumable work queue. The shared GPU wrapper locks and checks each selected device again."""

import time, os, subprocess, sys, fcntl
from idle_run import vacant, devices
from io_rx import EV, OUT, job, HERE, ARMS, source
from grading_rx import jobs
from selection import read


def active(pid):
    try:
        os.kill(pid, 0)
        return open("/proc/%d/stat" % pid).read().split()[2] != "Z"
    except (FileNotFoundError, ProcessLookupError):
        return False


def ready(name):
    mode, arm, folder = job(name)
    r, a, s = source(arm)
    return arm == "M200" or (r / a / f"verified-{s}.json").exists()


def main():
    guard = (OUT / "queue.lock").open("a")
    fcntl.flock(guard, fcntl.LOCK_EX | fcntl.LOCK_NB)
    sequence = ["p0_" + a for a in ["SS", "Skip-S", "WS", "M200", "A300", "D300", "WW"]]
    sequence += ["draw_" + a for a in ARMS]
    for t in [5, 10, 20, 50, 100]:
        sequence.extend(f"p1_{a}@{t}" for a in ARMS)
        if t == 20:
            sequence.extend("draw_" + a + "@20" for a in ARMS)
    assert sorted(sequence) == sorted(jobs())
    workers = {}
    attempts = {k: 0 for k in sequence}
    while True:
        for name in list(workers):
            if workers[name][0].poll() is not None:
                print("exit", name, workers.pop(name)[0].returncode, flush=True)
        todo = []
        for k in sequence:
            if (EV / k / "done.json").exists():
                continue
            note = OUT / (k + ".pid")
            if note.exists() and active(int(note.read_text())):
                continue
            if ready(k) and attempts[k] < 3:
                todo.append(k)
        if not todo and all((EV / k / "done.json").exists() for k in sequence):
            break
        if todo:
            try:
                cards = devices()
            except subprocess.SubprocessError:
                time.sleep(10)
                continue
            for g in (0, 2, 3, 4, 5, 6):
                if not todo:
                    break
                if not vacant(cards[g]) or g in {v[1] for v in workers.values()}:
                    continue
                if (
                    g in (4, 5, 6)
                    and not (
                        OUT / {4: "SS", 5: "Skip-S", 6: "WS"}[g] / "complete.json"
                    ).exists()
                ):
                    continue
                name = todo.pop(0)
                with (OUT / (name + ".log")).open("ab") as log:
                    proc = subprocess.Popen(
                        ["bash", str(HERE / "infer.sh"), name, str(g)],
                        stdout=log,
                        stderr=log,
                        stdin=subprocess.DEVNULL,
                        start_new_session=True,
                    )
                (OUT / (name + ".pid")).write_text(str(proc.pid))
                workers[name] = (proc, g)
                attempts[name] += 1
                print("launch", name, g, proc.pid, flush=True)
        time.sleep(6)
    for p, g in workers.values():
        p.wait()
    print("ALL DECODED", flush=True)


if __name__ == "__main__":
    main()
