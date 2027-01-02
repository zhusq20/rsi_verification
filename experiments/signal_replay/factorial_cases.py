"""Audit new passes from the matched-optimizer controls, keeping both original test files fixed."""

import argparse
from collections import Counter
import os

from codecontests_source import panels
from control_tasks import REGISTRY
from development_cases import ROOT, assemble, inputs
from diagnostics import RESULTS, table, write_csv
from extended_checks import additional, digest, full_programs, join, run_checks
from scoring_context import (
    DEST,
    MANIFEST,
    NEW,
    ORIGINAL,
    REFERENCE,
    verify,
    development_mode,
)
from factorial_report import ORDER, effects
from freeze import OUT
from legal_audit import execute
from selection import jsonl, read, records, save, sha

OUTPUT = DEST / "development"
METRICS = (
    "strict",
    "constructed",
    "expanded",
    "intersection",
    "no_wrong",
    "timeout",
    "runtime",
    "wrong",
    "added",
    "unstable",
)


def question_set(panel, preview=False):
    ids = set()
    summaries = {}
    for arm in NEW:
        folder = OUT / panel / arm
        if preview and not (folder / "summary.json").exists():
            continue
        meta = read(folder / "summary.json")
        summaries[arm] = sha(folder / "summary.json")
        n = 0
        for i in range(8 if panel == "original" else 4):
            path = folder / f"part-{i}.jsonl"
            assert sha(path) == meta["files"][path.name]
            for r in records(path):
                k = r["id"]
                if panel == "original" and not k.endswith("-full"):
                    continue
                if r["T"]:
                    ids.add(k.removesuffix("-full"))
                    n += 1
        assert n == meta["strict"]
    return ids, summaries


def previous(panel):
    old = inputs(panel)
    if ORIGINAL:
        return old
    # The original controls themselves were audited after the pilot. Reuse each
    # added example byte-for-byte across seeds as well as within a seed.
    loc = REFERENCE / "development" / panel
    meta = read(loc / "frozen.json")
    assert meta["cases"] == sha(loc / "cases.jsonl")
    assert meta["methods"] == sha(loc / "methods.jsonl")
    assert meta["base"] == sha(ROOT / panel / "frozen.json")
    assert not set(old).intersection(meta["new"])
    extra = {k: [] for k in meta["new"]}
    for r in records(loc / "cases.jsonl"):
        extra[r["id"]].append((r["input"], r["expected"]))
    assert sum(map(len, extra.values())) == meta["tests"]
    return {**old, **extra}


def base_digest(panel):
    path = ROOT if ORIGINAL else REFERENCE / "development"
    return sha(path / panel / "frozen.json")


def freeze(panel, preview):
    verify()
    old = previous(panel)
    ids, summaries = question_set(panel, preview)
    new = ids.difference(old)
    data = panels()
    methods = {k: h for k, h in REGISTRY.items() if data[k][0] == panel}
    if not ORIGINAL:
        from replica_tasks import REGISTRY as studies

        methods = {k: h for k, h in studies.items() if k in new}
    assert not set(old).intersection(methods)
    print("new questions", len(new), sorted(new), flush=True)
    itemized, checked = assemble(panel, new, methods, data, preview)
    if preview:
        return
    assert set(summaries) == set(NEW)
    loc = OUTPUT / panel
    jsonl(loc / "cases.jsonl", itemized)
    # There need not be any additional questions on a given panel.
    jsonl(loc / "methods.jsonl", checked)
    save(
        loc / "frozen.json",
        dict(
            plan=sha(MANIFEST),
            base=base_digest(panel),
            sources=summaries,
            ids=sorted(ids),
            new=sorted(new),
            tests=len(itemized),
            cases=sha(loc / "cases.jsonl"),
            methods=sha(loc / "methods.jsonl"),
        ),
        freeze=True,
    )


def read_cases(panel):
    loc = OUTPUT / panel
    manifest = read(loc / "frozen.json")
    old = previous(panel)
    ids, summaries = question_set(panel)
    assert sha(MANIFEST) == manifest["plan"]
    assert base_digest(panel) == manifest["base"]
    assert summaries == manifest["sources"] and sorted(ids) == manifest["ids"]
    assert sha(loc / "cases.jsonl") == manifest["cases"]
    assert sha(loc / "methods.jsonl") == manifest["methods"]
    assert sorted(ids.difference(old)) == manifest["new"]
    new = {k: [] for k in manifest["new"]}
    for r in records(loc / "cases.jsonl"):
        new[r["id"]].append((r["input"], r["expected"]))
    assert sum(map(len, new.values())) == manifest["tests"]
    assert {v["id"]: v["n"] for v in records(loc / "methods.jsonl")} == {
        k: len(c) for k, c in new.items()
    }
    return {k: v for k, v in {**old, **new}.items() if k in ids}


def grade(panel, workers, repeat):
    verify()
    loc = OUTPUT / panel
    tests = read_cases(panel)
    extra = additional()
    label = development_mode(panel)
    requests, rows = full_programs(extra, label)
    roster = [r for r in rows if r["strict"]]
    assert {r["id"] for r in roster} == set(tests)
    write_csv(loc / "roster.csv", rows, freeze=True)
    jobs = {h: (k, code) for h, (k, code, strict) in requests.items() if strict}
    assert set(jobs) == {r["program"] for r in roster}
    assert all(digest([k, code]) == h for h, (k, code) in jobs.items())
    small = execute(jobs, tests, workers)
    check = [
        dict(
            program=h,
            id=jobs[h][0],
            status=s,
            passed=int(set(s) <= {"P"}),
            wrong=int("W" in s),
            runtime=int("R" in s),
            timeout=int("T" in s),
        )
        for h, s in small.items()
    ]
    suffix = "-repeat" if repeat else ""
    write_csv(loc / f"checks{suffix}.csv", check, freeze=True)
    print(panel, len(small), "distinct programs", Counter(r["passed"] for r in check))
    changes = []
    if repeat:
        initial = table(loc / "checks.csv")
        for a, b in zip(check, initial, strict=True):
            assert a["program"] == b["program"]
            if a["status"] != b["status"]:
                changes.append(a["program"])
    save(
        loc / f"counts{suffix}.json",
        dict(
            programs=len(check),
            n=sum(map(len, small.values())),
            changed=changes,
            programs_sha=sha(loc / "roster.csv"),
            results_sha=sha(loc / f"checks{suffix}.csv"),
        ),
        freeze=True,
    )
    ext = run_checks(requests, extra, label, workers, repeat)
    join(rows, ext, extra, label, repeat)


def report(panel):
    loc = OUTPUT / panel
    tests = read_cases(panel)
    ext = RESULTS / f"upstream/expanded-{development_mode(panel)}"
    checks = {r["program"]: r for r in table(loc / "checks.csv")}
    repeated = {r["program"]: r for r in table(loc / "checks-repeat.csv")}
    assert set(checks) == set(repeated)
    index = {}
    for r, a, b in zip(
        table(loc / "roster.csv"),
        table(ext.with_suffix(".csv")),
        table(ext.with_name(ext.name + "-repeat.csv")),
        strict=True,
    ):
        assert all(a[k] == v == b[k] for k, v in r.items())
        k, h = r["id"], r["program"]
        strict = int(r["strict"])
        expanded = int(a["expanded"])
        assert expanded <= strict
        c = checks[h] if strict else {}
        dirty = int(strict and c["status"] != repeated[h]["status"])
        if strict:
            assert c["id"] == k and len(c["status"]) == len(tests[k])
        new = int(c.get("passed", 0))
        wrong = int(c.get("wrong", 0))
        index[r["model"], k] = dict(
            id=k,
            strict=strict,
            constructed=new,
            expanded=expanded,
            intersection=new * expanded,
            no_wrong=strict - wrong,
            timeout=int(c.get("timeout", 0)),
            runtime=int(c.get("runtime", 0)),
            wrong=wrong,
            added=int(bool(c.get("status"))),
            unstable=dirty,
        )
    for r in table(ROOT / panel / "programs.csv"):
        if ORIGINAL and r["model"] == "S":
            index["S", r["id"]] = dict(
                id=r["id"],
                strict=int(r["original"]),
                **{k: int(r[k]) for k in METRICS[1:]},
            )
    full = table(DEST / f"{panel}.csv")
    data = {m: [] for m in ORDER}
    for row in full:
        m = row["model"]
        if m in ORDER:
            r = index[m, row["id"]]
            assert r["strict"] == int(row["strict"])
            data[m].append(r)
    assert sum(map(len, data.values())) == len(index)
    overview = [
        dict(
            model=m,
            n=len(arm),
            **{k: sum(r[k] for r in arm) for k in METRICS},
        )
        for m, arm in data.items()
    ]
    measures = effects(data, panel, METRICS)
    write_csv(
        loc / "programs.csv",
        [dict(model=m, **r) for m in ORDER for r in data[m]],
        freeze=True,
    )
    write_csv(loc / "summary.csv", overview, freeze=True)
    write_csv(loc / "contrasts.csv", measures, freeze=True)
    print(*overview, sep="\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("action", choices=("preview", "freeze", "check", "report"))
    p.add_argument("--panel", choices=("original", "supplement"), default="original")
    p.add_argument("--repeat", action="store_true")
    p.add_argument("--workers", type=int, default=6)
    a = p.parse_args()
    assert not os.environ["CUDA_VISIBLE_DEVICES"] and 1 <= a.workers <= 12
    if a.action in ("preview", "freeze"):
        freeze(a.panel, a.action == "preview")
    elif a.action == "check":
        grade(a.panel, a.workers, a.repeat)
    else:
        report(a.panel)
