"""Grade model code exclusively via the existing CPU-only private runner. Resume by output file."""

import sys, os, time, subprocess, fcntl
from concurrent.futures import ThreadPoolExecutor
from io_rx import (
    EV,
    EPLAN,
    inputs,
    job,
    HERE,
    OUT,
    STOPS,
    read,
    records,
    sha,
    jsonl,
    save,
    ARMS,
    MODELS,
    CHECKS,
)
from evaluate import grade_rows
from evaluate_p0 import grade


def jobs():
    return (
        [f"p0_{a}" for a in MODELS]
        + [f"p1_{a}@{s - 400}" for s in CHECKS for a in ARMS]
        + [f"draw_{a}{s}" for s in ("", "@20") for a in ARMS]
    )


def verify(name):
    mode, arm, folder = job(name)
    qs = inputs(name, True)
    source = read(folder / "identity.json")
    assert source["plan"] == sha(EPLAN) and source["name"] == name
    assert source["io"] == sha(HERE / "io_rx.py")
    assert source["script"] == sha(
        HERE / ("draw_rx.py" if mode == "draw" else "greedy_rx.py")
    )
    draws = 1 if mode != "draw" else (4 if "@" in arm else 8)
    limit = 2048 if mode == "draw" else 4096
    data = {}
    for k, h in read(folder / "done.json").items():
        assert sha(folder / k) == h
        for g, r in zip(
            records(folder / k),
            records(folder / k.replace("batch-", "grade-")),
            strict=True,
        ):
            assert all(r[m] == v for m, v in g.items())
            words = r["tokens"]
            assert 0 < len(words) <= limit and set(words[:-1]).isdisjoint(STOPS)
            assert (words[-1] in STOPS) == r["stopped"]
            assert r["stopped"] or (len(words) == limit and not r["valid"])
            key = r["id"], r["slot"]
            assert key not in data
            data[key] = r
    ordered = []
    for i, q in enumerate(qs):
        for j in range(4, 8) if mode == "draw" and draws == 4 else range(draws):
            r = data[q["id"], j]
            assert r["seed"] == (742600000 + 8 * i + j if mode == "draw" else 0)
            t = r["tests"]
            assert len(t) == (len(q["examples"]) + len(q["hidden"]) if t else 0)
            assert r["valid"] == bool(t) and r["T"] == (set(t) == {"pass"})
            assert r["W"] == (set(t[: len(q["examples"])]) == {"pass"})
            ordered.append(r)
    assert len(data) == len(ordered) == draws * len(qs)
    dest = folder / "results.jsonl"
    jsonl(dest, ordered)
    save(
        folder / "summary.json",
        dict(
            n=len(data),
            plan=sha(EPLAN),
            identity=sha(folder / "identity.json"),
            digest=sha(dest),
            grade=sha(HERE / "grading_rx.py"),
        ),
        freeze=True,
    )
    print("verified", name, len(data), flush=True)


def serve(idx, n):
    scheduled = jobs()
    # A single sandbox judge handles both panels. Their question IDs are disjoint.
    qs = inputs("p0_SS", True) + inputs("p1_SS@5", True)
    by = {q["id"]: q for q in qs}
    assert len(by) == len(qs)
    with subprocess.Popen(
        ["/opt/conda/bin/python", "-B", __file__, "judge"],
        env=dict(os.environ, CUDA_VISIBLE_DEVICES=""),
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        text=True,
    ) as judge:
        assert judge.stdout.readline().strip() == "READY"
        while True:
            pending = [
                name for name in scheduled if not (EV / name / "summary.json").exists()
            ]
            if not pending:
                break
            busy = False
            for name in pending[idx:] + pending[:idx]:
                folder = EV / name
                if not folder.exists():
                    continue
                ready = (folder / "done.json").is_file()
                paths = sorted(folder.glob("batch-*.jsonl"))
                missing = [
                    f
                    for f in paths
                    if not f.with_name(f.name.replace("batch-", "grade-")).is_file()
                ]
                if ready and not missing:
                    with (folder / "merge.lock").open("a") as lock:
                        try:
                            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                        except BlockingIOError:
                            continue
                        if not (folder / "summary.json").exists():
                            verify(name)
                    busy = True
                for gen in missing:
                    path = gen.with_name(gen.name.replace("batch-", "grade-"))
                    with path.with_suffix(".lock").open("a") as lock:
                        try:
                            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                        except BlockingIOError:
                            continue
                        if path.exists():
                            continue
                        rows = records(gen)
                        grade_rows([by[r["id"]] for r in rows], rows, judge)
                        jsonl(path, rows)
                        print("grade", idx, name, gen.name, len(rows), flush=True)
                        busy = True
                    break
                if busy:
                    break
            if not busy:
                time.sleep(3)
        judge.stdin.close()
        assert judge.wait(timeout=60) == 0


if __name__ == "__main__":
    if sys.argv[1] == "judge":
        grade(inputs("p0_SS", True) + inputs("p1_SS@5", True))
    elif sys.argv[1] == "verify":
        verify(sys.argv[2])
    else:
        serve(int(sys.argv[1]), 5)
