"""Sensitivity to archive length and matching the other display.

Only training questions that occur in the fixed A diagnostic window are needed.
The original 'matched' run supplied the shared weights at step 200. All later
answers here come from A. No candidate is sent back to training.
"""

from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
import tempfile

from archive_audit import CACHE, DEST, legacy
from diagnostics import RESULTS, table, write_csv
from freeze import PREFIX, ORIGINAL, RUNS, SOURCE, original
from selection import BOTH, records, read, save, sha


def audit(workers=5):
    from batch_judge import private_runner
    from paid_worker import extract

    assert os.environ["CUDA_VISIBLE_DEVICES"] == ""
    assert sha(SOURCE / "matched/model-200.pt") == ORIGINAL["source_sha256"]
    assert read(PREFIX / "plan.json") == ORIGINAL
    pool, base = original()
    events = table(RESULTS / "fixed-A/events.csv")
    tasks = {r["id"] for r in events}
    programs = {}
    early = []
    for step in range(1, 201):
        for r in legacy(base, "matched", step):
            if r["id"] in tasks and r["tests"] == BOTH:
                code = extract(r)
                assert code
                h = hashlib.sha256(json.dumps([r["id"], code]).encode()).hexdigest()
                programs.setdefault(h, (r["id"], code))
                early.append(
                    dict(
                        id=r["id"], show=r["show"], step=step, slot=r["slot"], program=h
                    )
                )
    write_csv(DEST / "earlier-candidates.csv", early, freeze=True)
    seen = {r["program"] for r in table(DEST / "checks.csv")}
    missing = sorted(set(programs) - seen)
    print(
        "earlier hits",
        len(early),
        "unique",
        len(programs),
        "not checked yet",
        len(missing),
        flush=True,
    )
    raw = RUNS / "qwen3-400/code_formation.jsonl"
    assert (
        sha(raw) == "bd8cade7a0374ee33b4f8abfcb8d1df7d1760dac400ce7ec919faff6a664aa6a"
    )
    data = {q["id"]: q for q in records(raw) if q["id"] in tasks}
    todo = CACHE / "earlier"
    todo.mkdir(exist_ok=True, parents=True)
    checks = {}
    with tempfile.TemporaryDirectory() as tmp, ThreadPoolExecutor(workers) as ex:
        check = private_runner(tmp)
        for i in range(0, len(missing), 80):
            path = todo / f"step-{i}.json"
            tags = missing[i : i + 80]
            if not path.exists():
                jobs = {}
                for h in tags:
                    k, code = programs[h]
                    q = data[k]
                    jobs[h] = [
                        ex.submit(check, code, t) for t in q["examples"] + q["hidden"]
                    ]
                result = {}
                for h in tags:
                    k = programs[h][0]
                    t = [f.result() for f in jobs[h]]
                    pos = [data[k]["examples"].index(x) for x in pool[k]["pair"]]
                    result[h] = dict(
                        id=k,
                        strict=int(set(t) == {"pass"}),
                        hidden=int(t[-10:] == ["pass"] * 10),
                        recheck=int(all(t[j] == "pass" for j in pos)),
                        statuses="".join(
                            {"pass": "P", "wrong": "W", "runtime": "R", "timeout": "T"}[
                                x
                            ]
                            for x in t
                        ),
                    )
                save(path, result, freeze=True)
            vals = read(path)
            assert sorted(vals) == tags
            checks.update(vals)
            print("graded", len(checks), "/", len(missing), flush=True)
    write_csv(
        DEST / "earlier-checks.csv",
        [dict(program=k, **v) for k, v in checks.items()],
        freeze=True,
    )


def summarize():
    events = table(RESULTS / "fixed-A/events.csv")
    tasks = {r["id"] for r in events}
    checks = {
        r["program"]: r
        for f in ("checks.csv", "earlier-checks.csv")
        for r in table(DEST / f)
    }
    rows = table(DEST / "earlier-candidates.csv") + [
        r
        for r in table(DEST / "candidates.csv")
        if r["trajectory"] == "A-42" and r["id"] in tasks
    ]
    results = []
    for start, end in [
        (201, 300),
        (101, 200),
        (1, 100),
        (1, 200),
        (101, 300),
        (1, 300),
    ]:
        for mode in ("exact", "either_display"):

            def match(r):
                return r["id"], int(r["show"]) if mode == "exact" else None

            by = defaultdict(list)
            for r in rows:
                if start <= int(r["step"]) <= end:
                    c = checks[r["program"]]
                    assert c["id"] == r["id"]
                    by[match(r)].append(c)
            available = [by[match(r)] for r in events if match(r) in by]
            row = dict(
                start=start,
                end=end,
                match=mode,
                events=len(events),
                available=len(available),
            )
            for name in ("strict", "hidden"):
                row[name + "_first"] = sum(int(xs[0][name]) for xs in available)
                row[name + "_any"] = sum(
                    max(int(x[name]) for x in xs) for xs in available
                )
            results.append(row)
    assert (
        results[0]["available"] == 363
        and results[0]["strict_any"] == 134
        and results[0]["strict_first"] == 128
    )
    assert results[1]["available"] == 456 and results[1]["strict_any"] == 140
    write_csv(DEST / "windows.csv", results)
    print(results[-2:])


if __name__ == "__main__":
    import sys

    if "--summarize" not in sys.argv:
        audit()
    summarize()
