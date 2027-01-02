"""Re-execute *every* input on all tied failures with a separate interpreter per test."""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import os
import tempfile

from batch_judge import private_runner
from comparison_audit import STUDIES, audit_inputs
from diagnostics import RESULTS, table, write_csv
from extended_checks import LABELS, digest
from freeze import HERE, OUT, PREFIX
from paid_worker import extract
from selection import FIRST, LAST, read, records, save, sha
from train_small_audit import prepared
from upstream_cases import test_input

SPEC = HERE / "protocol/PARTIAL_CREDIT_zh.md"
OLD = RESULTS / "comparisons"
SMALL = RESULTS / "train-small/comparisons"
DEST = RESULTS / "partial-credit"
CACHE = OUT / "partial-credit"
TYPES = ("extra", "small", "public")
ARMS = "SARTWUM"


def series():
    tests, stamp = prepared()
    base, _ = audit_inputs()
    cases = {}
    for k, g in base.items():
        extra, mini, pub = g["extra"], tests[k]["small"], g["public"]
        assert len(extra) == 10 and (mini or k == "train706")
        data = extra + mini + pub
        assert len({test_input(x) for x, y in data}) == len(data)
        cases[k] = dict(extra=extra, small=mini, public=pub)
    return cases, [digest(base), stamp]


def frozen():
    rows = []
    refs = {}
    for study in STUDIES:
        p = OLD / study
        m = read(p / "selection.json")
        assert (
            m["roster"] == sha(p / "answers.csv") and m["answers"] == len(study) * 12800
        )
        assert (
            sha(p / "selection.json")
            == read(SMALL / study / "selection.json")["source"]
        )
        refs[study] = dict(
            groups=sha(p / "selection.json"),
            small=sha(SMALL / study / "selection.json"),
        )
        rows.extend(r for r in table(p / "answers.csv") if r["kind"] == "tie_rejected")
    assert len(rows) == 30588
    assert all(
        r["program"] and int(r["shown"]) == 1 and int(r["joint"]) == 0 for r in rows
    )
    assert len({r["program"] for r in rows}) == 27798
    return rows, refs


def library(rows):
    lookup = {
        (r["model"], int(r["step"]), 4 * int(r["group"]) + int(r["slot"])): r
        for r in rows
    }
    assert len(lookup) == len(rows)
    out = {}
    for m in ARMS:
        root = (PREFIX if m == "A" else OUT) / m
        study = next(s for s in STUDIES if m in s)
        proof = read(OLD / study / "selection.json")["batches"][m]
        for step in range(FIRST, LAST + 1):
            path = root / f"batch-{step}.jsonl"
            assert sha(path) == proof[step - FIRST]
            for i, r in enumerate(records(path)):
                x = lookup.pop((m, step, i), None)
                if x is None:
                    continue
                assert (
                    x["id"] == r["id"]
                    and int(x["show"]) == r["show"]
                    and int(x["slot"]) == r["slot"]
                )
                assert r["tests"][0] == "pass" and r["tests"][1] != "pass"
                code = extract(r)
                h = digest([r["id"], code])
                assert code and x["program"] == h
                if h in out:
                    assert out[h] == (r["id"], code)
                else:
                    out[h] = (r["id"], code)
    assert not lookup and len(out) == 27798
    return out


def select():
    cases, stamp = series()
    rows, refs = frozen()
    programs = library(rows)
    order = []
    for h, (k, _) in programs.items():
        order.append(dict(program=h, id=k, **{t: len(cases[k][t]) for t in TYPES}))
    write_csv(DEST / "roster.csv", order, freeze=True)
    counts = {k: sum(r[k] for r in order) for k in TYPES}
    save(
        DEST / "plan.json",
        dict(
            spec=sha(SPEC),
            refs=refs,
            source=stamp,
            roster=sha(DEST / "roster.csv"),
            answers=len(rows),
            programs=len(programs),
            groups=len(rows) // 4,
            arms=dict(Counter(r["model"] for r in rows)),
            tests_per_pass=counts,
        ),
        freeze=True,
    )
    print("F", len(rows) // 4, "groups", len(programs), "programs", counts, flush=True)
    return cases, programs


def grade(cases, programs, workers, repeat, block=128):
    folder = CACHE / ("repeat" if repeat else "first")
    folder.mkdir(exist_ok=True, parents=True)
    target = DEST / ("checks-repeat.csv" if repeat else "checks.csv")
    sha_plan = sha(DEST / "plan.json")
    order = list(programs)
    out = []
    if target.exists():
        assert [r["program"] for r in table(target)] == order
        return
    with tempfile.TemporaryDirectory() as tmp, ThreadPoolExecutor(workers) as pool:
        check = private_runner(tmp)

        def one(h):
            k, code = programs[h]
            return dict(
                id=k,
                program=h,
                **{
                    t: "".join(LABELS[check(code, c)] for c in cases[k][t])
                    for t in TYPES
                },
            )

        todo = {}
        for j in range(0, len(order), block):
            if not (folder / f"batch-{j}.json").is_file():
                for h in order[j : j + block]:
                    todo[h] = pool.submit(one, h)
        for j in range(0, len(order), block):
            chunk = order[j : j + block]
            cache = folder / f"batch-{j}.json"
            if not cache.is_file():
                save(
                    cache,
                    dict(plan=sha_plan, rows=[todo[h].result() for h in chunk]),
                    freeze=True,
                )
            g = read(cache)
            assert g["plan"] == sha_plan and [r["program"] for r in g["rows"]] == chunk
            out.extend(g["rows"])
            print("per-case", int(repeat), len(out), len(order), flush=True)
    write_csv(target, out, freeze=True)


def validate(repeat):
    path = DEST / ("checks-repeat.csv" if repeat else "checks.csv")
    roster = table(DEST / "roster.csv")
    plan = read(DEST / "plan.json")
    assert plan["roster"] == sha(DEST / "roster.csv") and plan["spec"] == sha(SPEC)
    grades = table(path)
    by = {r["program"]: r for r in grades}
    for r, z in zip(roster, grades, strict=True):
        assert r["program"] == z["program"] and r["id"] == z["id"]
        assert all(
            len(z[t]) == int(r[t]) and set(z[t]) <= set(LABELS.values()) for t in TYPES
        )
    seen = set()
    differences = Counter()
    for study in STUDIES:
        for folder, fields in [(OLD, ("extra", "public")), (SMALL, ("small",))]:
            p = folder / study / path.name
            assert read(p.with_suffix(".json"))["results"] == sha(p)
            for z in table(p):
                key = z["program"]
                if key not in by:
                    continue
                for t in fields:
                    if (key, t) in seen:
                        continue
                    seen.add((key, t))
                    a, b = z[t], by[key][t]
                    assert z["id"] == by[key]["id"] and (not a) == (not b)
                    differences[t] += int((set(a) <= {"P"}) != (set(b) <= {"P"}))
    assert len(seen) == len(roster) * len(TYPES)
    save(
        path.with_suffix(".json"),
        dict(
            plan=sha(DEST / "plan.json"),
            results=sha(path),
            prior_diff=differences,
            n=len(roster),
        ),
        freeze=True,
    )
    print("earlier conjunction vs all cases", repeat, differences, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("action", choices=("prepare", "check", "verify"))
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--run", choices=("both", "first", "repeat"), default="both")
    args = p.parse_args()
    assert not os.environ["CUDA_VISIBLE_DEVICES"]
    if args.action != "verify":
        cases, programs = select()
    if args.action != "prepare":
        for repeat in (False, True) if args.run == "both" else (args.run == "repeat",):
            if args.action == "check":
                grade(cases, programs, args.workers, repeat)
            validate(repeat)
