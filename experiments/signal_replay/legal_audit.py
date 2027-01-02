"""Freeze additional legal cases and then check a fixed set of archived programs."""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import os
import tempfile

from batch_judge import private_runner
from codecontests_source import CACHE, panels
from diagnostics import RESULTS, table, write_csv
from extended_checks import LABELS, digest
from freeze import HERE, load
from legal_cases import load_all, line
from paid_worker import extract
from selection import jsonl, save, sha, read, records
from upstream_cases import test_input

DEST = RESULTS / "legal"
DESIGN = HERE / "protocol/LEGAL_CASES_zh.md"


def frame():
    selected = [
        r for r in table(RESULTS / "fixed-A/prompt_weights.csv") if int(r["covered"])
    ]
    assert len(selected) == 126 and sum(int(r["covered"]) for r in selected) == 363
    return selected


def freeze_cases(partial, preview=False):
    registry = load_all()
    data = panels()
    ids = {r["id"] for r in frame()}
    assert len(ids) == 85
    if partial:
        ids = {k for k in ids if len(data[k][1]["examples"]) == 2}
        assert len(ids) == 24
    assert {f"train{i}" for i in registry} <= {r["id"] for r in frame()}
    sources = defaultdict(set)
    for j in range(1, 40):
        for k, tests in read(CACHE / "generated" / f"{j}.json").items():
            if k in ids:
                sources[k] = {test_input(x) for x, y in tests}
    rows = []
    by = []
    for k in sorted(ids, key=lambda k: int(k[5:])):
        ident = int(k[5:])
        if ident not in registry and preview:
            continue
        h = registry[ident]
        _, q = data[k]
        observed = {test_input(x) for x, y in q["examples"] + q["hidden"]}
        count = 0
        for x, y in q["examples"]:
            try:
                actual = line(h.answer(x))
            except NotImplementedError:
                continue
            if actual.split() != y.split():
                raise ValueError((k, x[:90], actual[:130], y[:130]))
            count += 1
        cases = {}
        for x in h.inputs:
            sig = test_input(x)
            if sig in observed:
                continue
            assert x.endswith("\n") and sig and len(x) < 65536
            y = line(h.answer(x)).rstrip("\n") + "\n"
            assert len(y) < 65536
            if sig in cases:
                assert cases[sig] == y
                continue
            cases[sig] = y
            rows.append(
                dict(
                    id=k,
                    index=len(cases),
                    input=x,
                    expected=y,
                    in_generated=int(sig in sources[k]),
                )
            )
        row = dict(
            id=k,
            public=len(q["examples"]),
            public_checked=count,
            added=len(cases),
            distinct_outputs=len(set(cases.values())),
            overlap=len(set(cases) & sources[k]),
            reason=h.reason,
        )
        if preview and (count == 0 or len(cases) < 5 or row["distinct_outputs"] < 2):
            print("inspect", row)
        if not preview:
            assert count >= 1 and len(cases) >= 5, (k, row)
        by.append(row)
    print(
        "questions",
        len(by),
        "checks",
        len(rows),
        "public cross-checks",
        sum(r["public_checked"] for r in by),
        "overlap",
        sum(r["overlap"] for r in by),
    )
    if preview:
        return
    root = DEST / ("two-public" if partial else "all")
    root.mkdir(exist_ok=True, parents=True)
    jsonl(root / "cases.jsonl", rows)
    write_csv(root / "methods.csv", by, freeze=True)
    if not partial:
        subset = records(DEST / "two-public/cases.jsonl")
        assert [r for r in rows if r["id"] in {v["id"] for v in subset}] == subset
    save(
        root / "frozen.json",
        dict(
            protocol=sha(DESIGN),
            cases=sha(root / "cases.jsonl"),
            methods=sha(root / "methods.csv"),
            tasks=len(by),
            n=len(rows),
        ),
        freeze=True,
    )


def read_cases():
    root = DEST / "all"
    proof = read(root / "frozen.json")
    assert proof["protocol"] == sha(DESIGN)
    assert proof["cases"] == sha(root / "cases.jsonl") and proof["methods"] == sha(
        root / "methods.csv"
    )
    out = defaultdict(list)
    for r in records(root / "cases.jsonl"):
        out[r["id"]].append((r["input"], r["expected"]))
    assert len(out) == proof["tasks"] == 85
    return out


def execute(requests, cases, workers):
    assert not os.environ["CUDA_VISIBLE_DEVICES"]
    with tempfile.TemporaryDirectory() as tmp, ThreadPoolExecutor(workers) as executor:
        check = private_runner(tmp)
        jobs = {
            h: [executor.submit(check, program, t) for t in cases[k]]
            for h, (k, program) in sorted(requests.items())
        }
        return {
            h: "".join(LABELS[j.result()] for j in series) for h, series in jobs.items()
        }


def arch(workers, repeat):
    _, _, _, bank = load()
    cases = read_cases()
    data = panels()
    requests = {}
    example_status = {}
    for r in frame():
        k = r["id"]
        q = k, int(r["show"])
        prog = extract(bank[q])
        h = digest([k, prog])
        requests[h] = (k, prog)
        example_status[q] = h
    statuses = execute(requests, cases, workers)
    rows = []
    for r in frame():
        k = r["id"]
        h = example_status[k, int(r["show"])]
        t = statuses[h]
        assert len(t) == len(cases[k]) and t
        public = int(r["public"])
        strict = int(r["strict"])
        small = int(set(t) == {"P"})
        rows.append(
            dict(
                id=k,
                show=r["show"],
                program=h,
                visits=int(r["covered"]),
                public_n=len(data[k][1]["examples"]),
                public=public,
                strict=strict,
                statuses=t,
                small=small,
                public_small=small * public,
                intersection=small * strict,
                missed_by_original=strict * (1 - small),
                missed_by_small=(1 - strict) * small * public,
            )
        )
    tag = "-repeat" if repeat else ""
    write_csv(DEST / f"checks{tag}.csv", rows)
    summary = []
    for name, g in (
        ("all", rows),
        ("two", [r for r in rows if r["public_n"] == 2]),
        ("more", [r for r in rows if r["public_n"] > 2]),
    ):
        for scale in ("prompts", "visits"):
            total = Counter()
            for r in g:
                n = r["visits"] if scale == "visits" else 1
                total.update(
                    n=n,
                    **{
                        k: n * r[k]
                        for k in (
                            "public",
                            "strict",
                            "small",
                            "public_small",
                            "intersection",
                            "missed_by_original",
                            "missed_by_small",
                        )
                    },
                )
            summary.append(
                dict(
                    stratum=name, weight=scale, tasks=len({x["id"] for x in g}), **total
                )
            )
            print(summary[-1])
    write_csv(DEST / f"summary{tag}.csv", summary)
    if repeat:
        old = table(DEST / "checks.csv")
        diff = [
            r["program"]
            for r, q in zip(rows, old, strict=True)
            if r["statuses"] != q["statuses"]
        ]
        save(
            DEST / "repeat.json",
            dict(
                changed=diff,
                programs=len(requests),
                cases=sum(map(len, statuses.values())),
            ),
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("stage", choices=("preview", "freeze", "check"))
    p.add_argument("--partial", action="store_true")
    p.add_argument("--repeat", action="store_true")
    p.add_argument("--workers", type=int, default=7)
    a = p.parse_args()
    if a.stage == "check":
        arch(a.workers, a.repeat)
    else:
        freeze_cases(a.partial, a.stage == "preview")
