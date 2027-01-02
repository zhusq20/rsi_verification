"""Freeze small supplemental examples for development tasks with a full-prompt pass."""

import argparse
from collections import Counter, defaultdict
from codecontests_source import panels
from dev_cases import load
from diagnostics import RESULTS, table, write_csv
from extended_checks import additional, folders, digest
from freeze import HERE
from legal_audit import execute
from legal_cases import line
from paid_worker import extract
from diagnostics import SCORES, CONTRASTS
from selection import sha, read, records, save, jsonl
from upstream_cases import test_input
from extended_report import effect, question_order
from statistics import mean

ROOT = RESULTS / "development"
DESIGN = HERE / "protocol/DEVELOPMENT_CASES_zh.md"


def population(panel, preview):
    a = [
        r
        for r in table(RESULTS / "upstream/expanded-early.csv")
        if r["panel"] == panel and int(r["strict"])
    ]
    pilot = RESULTS / f"pilot-42/{panel}.csv"
    b = (
        [r for r in table(pilot) if int(r["strict"])]
        if not preview or pilot.exists()
        else []
    )
    return {r["id"] for r in a + b}


def assemble(panel, ids, registry, d, preview, exhausted=(), validators=None):
    """Build and check only the supplied registry against a specified question set."""
    missing = ids - set(registry)
    extra = set(registry) - ids
    if not preview:
        assert not missing and not extra, (sorted(missing), sorted(extra))
    itemized = []
    methods = []
    ext = {} if preview else additional()
    for k in sorted(registry, key=lambda k: int(k.lstrip("tesrain"))):
        h = registry[k]
        q = d[k][1]
        checker = (validators or {}).get(k)
        gone = 0
        for x, y in q["examples"]:
            try:
                result = line(h.answer(x))
            except NotImplementedError:
                gone += 1
                continue
            if checker:
                assert checker(x, result.split()) and checker(x, y.split()), k
            elif result.split() != y.split():
                raise ValueError((k, x[:137], result[:135], y[:135]))
        examples = len(q["examples"]) - gone
        old = {test_input(x) for x, y in q["examples"] + q["hidden"]}
        known = {test_input(x) for series in ext.get(k, {}).values() for x, y in series}
        ordered = {}
        for x in h.inputs:
            raw = test_input(x)
            if raw in old:
                continue
            assert raw and x.endswith("\n") and len(x) < 65536
            y = line(h.answer(x)).rstrip("\n") + "\n"
            assert len(y) < 65536
            if checker:
                assert checker(x, y.split())
            assert raw not in ordered or ordered[raw] == y
            if raw not in ordered:
                ordered[raw] = y
                itemized.append(
                    dict(
                        id=k,
                        index=len(ordered),
                        input=x,
                        expected=y,
                        in_expanded=int(raw in known),
                    )
                )
        r = dict(
            id=k,
            public=len(q["examples"]),
            checked=examples,
            n=len(ordered),
            outputs=len(set(ordered.values())),
            overlap=len(set(ordered) & known),
            method=h.reason,
        )
        if not examples or r["n"] < 5 or r["outputs"] < 2:
            print("inspect", r)
        if not preview:
            assert examples > 0
            if not r["n"] and k not in exhausted:
                # All 12 permissible integers are already in the original suite.
                assert k == "train60"
                assert {int(x) for x in old} == set(range(1, 13))
                assert all(
                    line(h.answer(x)).split() == y.split()
                    for x, y in q["examples"] + q["hidden"]
                )
        methods.append(r)
    print(
        panel,
        len(methods),
        "of",
        len(ids),
        "tasks",
        len(itemized),
        "tests",
        sum(r["checked"] for r in methods),
        "cross-checks",
        sum(r["overlap"] for r in methods),
        "overlap",
    )
    if preview:
        print(
            "outside frame",
            sorted(extra),
            "remaining",
            sorted([int(k.lstrip("tesrain")) for k in missing])[:22],
        )
    return itemized, methods


def freeze(panel, preview=False):
    ids = population(panel, preview)
    d = panels()
    pool = load()
    registry = {k: h for k, h in pool.items() if d[k][0] == panel}
    itemized, methods = assemble(panel, ids, registry, d, preview)
    if preview:
        return
    path = ROOT / panel
    jsonl(path / "cases.jsonl", itemized)
    write_csv(path / "methods.csv", methods, freeze=True)
    save(
        path / "frozen.json",
        dict(
            design=sha(DESIGN),
            tasks=len(ids),
            tests=len(itemized),
            cases=sha(path / "cases.jsonl"),
            methods=sha(path / "methods.csv"),
            sources={
                str(p.relative_to(HERE)): sha(p)
                for p in (
                    RESULTS / "upstream/expanded-early.csv",
                    SCORES / f"{panel}.csv",
                )
            },
        ),
        freeze=True,
    )


def inputs(panel):
    path = ROOT / panel
    manifest = read(path / "frozen.json")
    assert (
        sha(DESIGN) == manifest["design"]
        and sha(path / "cases.jsonl") == manifest["cases"]
        and sha(path / "methods.csv") == manifest["methods"]
    )
    assert all(sha(HERE / k) == v for k, v in manifest["sources"].items())
    cases = {r["id"]: [] for r in table(path / "methods.csv")}
    for r in records(path / "cases.jsonl"):
        cases[r["id"]].append((r["input"], r["expected"]))
    assert set(cases) == population(panel, False)
    return cases


def grade(panel, repeat, workers):
    cases = inputs(panel)
    selection = []
    requests = {}
    for stage in ("early", "pilot"):
        for p, m, seed, folder in folders(stage):
            if p != panel:
                continue
            meta = read(folder / "summary.json")
            total = 0
            for j in range(8 if p == "original" else 4):
                path = folder / f"part-{j}.jsonl"
                assert sha(path) == meta["files"][path.name]
                for q in records(path):
                    if p == "original" and not q["id"].endswith("-full"):
                        continue
                    k = q["id"].removesuffix("-full")
                    h = ""
                    if q["T"]:
                        src = extract(q)
                        assert src and k in cases
                        total += 1
                        h = digest([k, src])
                        requests[h] = (k, src)
                    selection.append(
                        dict(
                            model=m,
                            seed=seed,
                            id=k,
                            original=int(q["T"]),
                            program=h,
                            stage=stage,
                        )
                    )
            assert total == meta["strict"]
    assert len(selection) == 10 * (214 if panel == "original" else 256)
    path = ROOT / panel
    write_csv(path / "roster.csv", selection, freeze=True)
    print(
        len(requests),
        "programs",
        sum(len(cases[k]) for k, c in requests.values()),
        "executions",
        flush=True,
    )
    results = execute(requests, cases, workers)
    check = [
        dict(
            program=h,
            id=requests[h][0],
            status=s,
            pass_new=int(set(s) <= {"P"}),
            wrong=int("W" in s),
            runtime=int("R" in s),
            timeout=int("T" in s),
        )
        for h, s in results.items()
    ]
    suffix = "-repeat" if repeat else ""
    write_csv(path / f"checks{suffix}.csv", check)
    print(
        "distinct",
        Counter((r["pass_new"], r["wrong"], r["runtime"], r["timeout"]) for r in check),
    )
    if repeat:
        initial = table(path / "checks.csv")
        differences = [
            r["program"]
            for r, b in zip(initial, check, strict=True)
            if b["program"] != r["program"] or b["status"] != r["status"]
        ]
        save(
            path / "repeat.json",
            dict(
                changed=differences,
                programs=len(results),
                cases=sum(map(len, results.values())),
            ),
        )


def summarize(panel):
    path = ROOT / panel
    inputs(panel)
    source = table(path / "roster.csv")
    scores = {r["program"]: r for r in table(path / "checks.csv")}
    repeat = {r["program"]: r for r in table(path / "checks-repeat.csv")}
    upstream = {
        (r["model"], r["seed"], r["id"]): r
        for s in ("early", "pilot")
        for r in table(RESULTS / f"upstream/expanded-{s}.csv")
        if r["panel"] == panel
    }
    rows = []
    for r in source:
        obs = upstream[r["model"], r["seed"], r["id"]]
        h = r["program"]
        assert r["original"] == obs["strict"]
        if h:
            assert h == obs["program"] and scores[h]["id"] == r["id"]
        new = int(scores[h]["pass_new"]) if h else 0
        again = int(repeat[h]["pass_new"]) if h else 0
        stable = int(h != "" and scores[h]["status"] == repeat[h]["status"])
        exp = int(obs["expanded"])
        rows.append(
            dict(
                **r,
                constructed=new,
                second=again,
                expanded=exp,
                intersection=new * exp,
                unstable=int(bool(h) and not stable),
                added=int(bool(h) and bool(scores[h]["status"])),
                no_wrong=int(bool(h) and not int(scores[h]["wrong"])),
                timeout=int(scores[h]["timeout"]) if h else 0,
                runtime=int(scores[h]["runtime"]) if h else 0,
                wrong=int(scores[h]["wrong"]) if h else 0,
            )
        )
    write_csv(path / "programs.csv", rows)
    report = []
    for stage in ("early", "pilot"):
        for a, b in [("D", "B")] if stage == "early" else CONTRASTS:
            for entire in [True, False] if panel == "original" else [True]:
                for metric in (
                    "original",
                    "constructed",
                    "expanded",
                    "intersection",
                    "second",
                    "no_wrong",
                ):

                    def arm(m):
                        return {
                            (r["id"], r["seed"]): int(r[metric])
                            for r in rows
                            if r["model"] == m
                            and (entire or r["id"] not in ("test101", "test143"))
                        }

                    t, u = arm(a), arm(b)
                    assert set(t) == set(u)
                    by = defaultdict(list)
                    for k in t:
                        by[k[0]].append(t[k] - u[k])
                    r = dict(
                        panel=panel,
                        stage=stage,
                        keep="all" if entire else "without_known",
                        metric=metric,
                        a=a,
                        b=b,
                        n=len(t),
                        left=sum(t.values()),
                        right=sum(u.values()),
                        left_only=sum(t[k] > u[k] for k in t),
                        right_only=sum(t[k] < u[k] for k in t),
                        **effect(
                            [mean(by[k]) for k in question_order(by, stage, panel)]
                        ),
                    )
                    report.append(r)
                    if (
                        a + b in ("TR", "DB")
                        and entire
                        and metric in ("constructed", "intersection")
                    ):
                        print(r)
    write_csv(path / "contrasts.csv", report)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("stage", choices=("preview", "freeze", "check", "report"))
    p.add_argument("--panel", choices=("original", "supplement"), default="original")
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--repeat", action="store_true")
    a = p.parse_args()
    if a.stage == "check":
        grade(a.panel, a.repeat, a.workers)
    elif a.stage == "report":
        summarize(a.panel)
    else:
        freeze(a.panel, a.stage == "preview")
