"""Run only through the original CPU private judge, as completed batches appear."""

import fcntl
import os
import subprocess
import sys
import time
from io_rx import EV, EPLAN, check_plan, identity, questions
from replica import SEED
from selection import STOPS, STATUSES, jsonl, read, save, records, sha
from evaluate import grade_rows
from evaluate_p0 import grade


def verify(name, qs):
    panel, arm = name.split("_")
    path = EV / name
    ident = read(path / "identity.json")
    assert ident == dict(name=name, seed=SEED, model=identity(arm), plan=sha(EPLAN))
    check_plan()
    out = {}
    for k, h in read(path / "done.json").items():
        assert sha(path / k) == h
        for gen, r in zip(
            records(path / k),
            records(path / k.replace("batch-", "grade-")),
            strict=True,
        ):
            assert all(r[t] == v for t, v in gen.items())
            words = r["tokens"]
            assert (
                r["id"] not in out
                and 0 < len(words) <= 4096
                and set(words[:-1]).isdisjoint(STOPS)
            )
            assert (words[-1] in STOPS) == r["stopped"]
            assert r["stopped"] or (len(words) == 4096 and not r["valid"])
            assert r["slot"] == r["seed"] == 0
            out[r["id"]] = r
    assert len(out) == len(qs)
    for q in qs:
        r = out[q["id"]]
        t = r["tests"]
        assert (
            len(t) in (0, len(q["examples"]) + len(q["hidden"])) and set(t) <= STATUSES
        )
        assert r["valid"] == bool(t) and r["T"] == (set(t) == {"pass"})
        assert r["public_count"] == len(q["examples"]) and r["W"] == (
            set(t[: r["public_count"]]) == {"pass"}
        )
    dest = path / "results.jsonl"
    jsonl(dest, (out[q["id"]] for q in qs))
    save(
        path / "summary.json",
        dict(
            n=len(out),
            digest=sha(dest),
            identity=sha(path / "identity.json"),
            plan=sha(EPLAN),
        ),
        freeze=True,
    )
    print("verified", name, len(out))


def collect(name):
    check_plan()
    folder = EV / name
    folder.mkdir(parents=True, exist_ok=True)
    guard = (folder / "grade.lock").open("a")
    fcntl.flock(guard, fcntl.LOCK_EX | fcntl.LOCK_NB)
    panel = name.split("_")[0]
    qs = questions(panel, "questions")
    by = {q["id"]: q for q in qs}
    start = time.monotonic()
    with subprocess.Popen(
        [sys.executable, "-B", __file__, "judge", panel],
        env=dict(os.environ, CUDA_VISIBLE_DEVICES=""),
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        text=True,
    ) as judge:
        assert judge.stdout.readline().strip() == "READY"
        try:
            while True:
                ready = (folder / "done.json").exists()
                for f in sorted(folder.glob("batch-*.jsonl")):
                    dst = f.with_name(f.name.replace("batch-", "grade-"))
                    if dst.exists():
                        continue
                    rows = records(f)
                    grade_rows([by[r["id"]] for r in rows], rows, judge)
                    jsonl(dst, rows)
                    print("graded", name, f.name, len(rows), flush=True)
                if ready:
                    break
                if time.monotonic() - start > 3600:
                    raise TimeoutError(name)
                time.sleep(3)
        finally:
            judge.stdin.close()
            assert judge.wait(timeout=60) == 0
    verify(name, qs)


if __name__ == "__main__":
    if sys.argv[1] == "judge":
        grade(questions(sys.argv[2], "questions"))
    else:
        collect(sys.argv[1])
