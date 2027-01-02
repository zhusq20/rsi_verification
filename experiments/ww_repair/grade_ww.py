"""Independent per-test sandbox grading, followed by masked source interventions."""

from concurrent.futures import ThreadPoolExecutor
import fcntl
import os
import subprocess
import sys
import tempfile
import time

from io_rx import EV, EPLAN, checked, receipt
from selection import STOPS, STATUSES, read, save, sha, jsonl, records
from evaluate import grade_rows
from evaluate_p0 import grade


def probes(by_id, qs):
    from check_behavior import single
    from compare_history import specific
    from batch_judge import private_runner
    from monitor import code

    pending = {}
    findings = {}
    with tempfile.TemporaryDirectory() as tmp, ThreadPoolExecutor(8) as ex:
        check = private_runner(tmp)
        for r in checked("roster"):
            a, b, c, *extra = r["tests"]
            for mode in ("one", "two"):
                ids = [f"{r['id']}-{mode}-{j}" for j in (0, 1)]
                item = dict(
                    body=r["body"],
                    pair=[b, c],
                    extra=extra,
                    programs=[code(by_id[k]) for k in ids],
                )
                for j, k in enumerate(ids):
                    row = by_id[k]
                    t = row["tests"]
                    n = len(qs[k]["examples"])
                    assert qs[k]["hidden"][2 if mode == "one" else 1 :] == extra
                    if row["W"] and t[n] == "wrong" and "wrong" in t[3:]:
                        pending[k] = (
                            ex.submit(single, check, item, j),
                            item["pair"][j][0],
                        )
        for k, (f, x) in pending.items():
            p = f.result()
            p["targeted"] = p["kind"] in ("terminal", "fixed") or (
                p["kind"] == "branch" and specific(p["decision"]["branch"], x)
            )
            findings[k] = p
    return findings


def collect(name):
    folder = EV / name
    folder.mkdir(exist_ok=True, parents=True)
    lock = (folder / "grade.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    info = receipt(name)
    qs = {q["id"]: q for q in checked("questions")}
    t0 = time.monotonic()
    with subprocess.Popen(
        [sys.executable, "-B", __file__, "judge"],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        text=True,
        env=dict(os.environ, CUDA_VISIBLE_DEVICES=""),
    ) as judge:
        assert judge.stdout.readline().strip() == "READY"
        try:
            while True:
                done = (folder / "done.json").exists()
                for path in sorted(folder.glob("batch-*.jsonl")):
                    dest = path.with_name(path.name.replace("batch-", "grade-"))
                    if dest.exists():
                        continue
                    rows = records(path)
                    grade_rows([qs[r["id"]] for r in rows], rows, judge)
                    jsonl(dest, rows)
                    print("graded", name, path.name, flush=True)
                if done:
                    break
                if time.monotonic() - t0 > 3600:
                    raise TimeoutError(name)
                time.sleep(3)
        finally:
            judge.stdin.close()
            assert judge.wait(timeout=60) == 0
    assert read(folder / "identity.json") == info
    answers = {}
    done = read(folder / "done.json")
    assert set(done) == {f.name for f in folder.glob("batch-*.jsonl")}
    for filename, h in done.items():
        assert sha(folder / filename) == h
        for gen, row in zip(
            records(folder / filename),
            records(folder / filename.replace("batch-", "grade-")),
            strict=True,
        ):
            assert all(row[k] == v for k, v in gen.items())
            k = row["id"]
            tokens = row["tokens"]
            assert (
                k not in answers
                and 0 < len(tokens) <= 4096
                and set(tokens[:-1]).isdisjoint(STOPS)
            )
            assert (tokens[-1] in STOPS) == row["stopped"] and (
                row["stopped"] or len(tokens) == 4096
            )
            assert row["seed"] == row["slot"] == 0
            t = row["tests"]
            n = len(qs[k]["examples"])
            assert n == row["public_count"] and len(t) in (0, 10) and set(t) <= STATUSES
            assert row["valid"] == bool(t) and (row["stopped"] or not t)
            assert row["W"] == (set(t[:n]) == {"pass"}) and row["T"] == (
                set(t) == {"pass"}
            )
            answers[k] = row
    assert answers.keys() == qs.keys()
    jsonl(folder / "results.jsonl", (answers[k] for k in qs))
    if not (folder / "probes.json").exists():
        save(folder / "probes.json", probes(answers, qs), freeze=True)
    save(
        folder / "summary.json",
        dict(
            name=name,
            n=len(qs),
            plan=sha(EPLAN),
            files={
                f: sha(folder / f)
                for f in ("identity.json", "done.json", "results.jsonl", "probes.json")
            },
        ),
        freeze=True,
    )
    print("verified", name, len(qs), flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "judge":
        grade(checked("questions"))
    else:
        collect(sys.argv[1])
