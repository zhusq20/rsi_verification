"""Use the same constructed checks for a demand-weighted and a uniform sample."""

import argparse
from collections import Counter, defaultdict
from bank_cases import load
from legal_cases import line
from codecontests_source import panels
from diagnostics import RESULTS, table, write_csv
from development_cases import assemble
from freeze import HERE
from legal_audit import read_cases, execute
from selection import sha, save, records, jsonl, read

DEST = RESULTS / "full-bank"
DESIGN = HERE / "protocol/FULL_BANK_zh.md"


def frame():
    old = read_cases()
    all_ids = {r["id"] for r in table(RESULTS / "bank.csv")}
    assert set(old) < all_ids and len(all_ids) == 226
    return all_ids - set(old)


def prepare(preview=False):
    data = panels()
    registry = load()
    ids = frame()
    assert set(registry) <= ids
    finite = {"train706"}
    rows, methods = assemble("training", ids, registry, data, preview, exhausted=finite)
    if preview:
        print("next", sorted([int(k[5:]) for k in ids - set(registry)])[:22])
        return
    assert set(registry) == ids and len(ids) == 141
    repeated = []
    for k in sorted(finite):
        q = data[k][1]
        old = {x.strip(): y.split() for x, y in q["examples"] + q["hidden"]}
        domain = registry[k]
        valid = {x.strip() for x in domain.inputs}
        assert valid <= old.keys() and len(valid) == len(domain.inputs)
        if k == "train706":
            assert len(valid) == 8 and all(
                len(s) == 3 and set(s) <= set("RS") for s in valid
            )
            assert len(old.keys() - valid) == 5
        for x in domain.inputs:
            y = line(domain.answer(x))
            assert y.split() == old[x.strip()]
            repeated.append(dict(id=k, input=x, expected=y + "\n"))
    jsonl(DEST / "exhausted.jsonl", repeated)
    write_csv(DEST / "methods.csv", methods, freeze=True)
    jsonl(DEST / "cases.jsonl", rows)
    save(
        DEST / "frozen.json",
        dict(
            tasks=len(ids),
            tests=len(rows),
            plan=sha(DESIGN),
            exhausted=sha(DEST / "exhausted.jsonl"),
            original=sha(RESULTS / "legal/all/frozen.json"),
            frame=sha(RESULTS / "bank.csv"),
            cases=sha(DEST / "cases.jsonl"),
            methods=sha(DEST / "methods.csv"),
            modules={
                p.name: sha(p) for p in sorted((HERE / "bank_cases").glob("*.py"))
            },
        ),
        freeze=True,
    )


def inputs():
    details = read(DEST / "frozen.json")
    assert details["plan"] == sha(DESIGN) and details["original"] == sha(
        RESULTS / "legal/all/frozen.json"
    )
    assert details["frame"] == sha(RESULTS / "bank.csv")
    assert details["cases"] == sha(DEST / "cases.jsonl") and details["methods"] == sha(
        DEST / "methods.csv"
    )
    assert all(sha(HERE / "bank_cases" / p) == h for p, h in details["modules"].items())
    old = read_cases()
    extra = {r["id"]: [] for r in table(DEST / "methods.csv")}
    assert set(extra) == frame()
    for r in records(DEST / "cases.jsonl"):
        extra[r["id"]].append((r["input"], r["expected"]))
    assert sum(map(len, extra.values())) == details["tests"]
    assert sha(DEST / "exhausted.jsonl") == details["exhausted"]
    for r in records(DEST / "exhausted.jsonl"):
        extra[r["id"]].append((r["input"], r["expected"]))
    return {**old, **extra}


def sources():
    from archive_audit import track
    from freeze import original

    p, s = original()
    pool = {}
    out, _ = track(p, s, "A", 42, pool)
    ref = [
        r
        for r in table(RESULTS / "archive/candidates.csv")
        if r["trajectory"] == "A-42"
    ]
    assert [{k: str(v) for k, v in r.items()} for r in out] == ref
    assert len(pool) == 2541 and len(out) == 4662
    return pool


def run(workers, repeat):
    cases = inputs()
    pool = sources()
    print(
        len(pool),
        "programs",
        sum(len(cases[k]) for k, src in pool.values()),
        "tests",
        flush=True,
    )
    trial = execute(pool, cases, workers)
    suffix = "-repeat" if repeat else ""
    rows = [dict(program=h, id=pool[h][0], statuses=z) for h, z in trial.items()]
    write_csv(DEST / f"checks{suffix}.csv", rows, freeze=True)
    old = {r["program"]: r["statuses"] for r in table(RESULTS / "legal/choices.csv")}
    changes = [h for h, t in old.items() if t != trial[h]]
    diff = []
    if repeat:
        before = table(DEST / "checks.csv")
        diff = [r["program"] for r, b in zip(rows, before, strict=True) if r != b]
    report = dict(
        tests=sum(map(len, trial.values())),
        programs=len(rows),
        old=len(old),
        different=changes,
        repeat_changes=diff,
    )
    save(DEST / f"check{suffix}.json", report, freeze=True)
    print(str(report)[:400])


def program_groups():
    checks = {r["program"]: r for r in table(DEST / "checks.csv")}
    audit = {r["program"]: r for r in table(RESULTS / "archive/checks.csv")}
    groups = defaultdict(list)
    for r in table(RESULTS / "archive/candidates.csv"):
        if r["trajectory"] != "A-42":
            continue
        h = r["program"]
        k = r["id"]
        a = checks[h]
        b = audit[h]
        assert k == a["id"] == b["id"]
        assert a["statuses"]
        small = int(set(a["statuses"]) == {"P"})
        groups[k, int(r["show"])].append(
            dict(
                id=k,
                show=int(r["show"]),
                step=int(r["step"]),
                slot=int(r["slot"]),
                program=h,
                first=int(r["first"]),
                public=int(b["public"]),
                strict=int(b["strict"]),
                small=small,
                public_small=small * int(b["public"]),
                intersection=small * int(b["strict"]),
                tests=b["statuses"][-10:],
                wrong=int("W" in a["statuses"]),
                runtime=int("R" in a["statuses"]),
                timeout=int("T" in a["statuses"]),
            )
        )
    assert len(groups) == 420 and sum(map(len, groups.values())) == 4662
    for g in groups.values():
        assert g[0]["first"] == 1 and sum(r["first"] for r in g) == 1
    return groups


def report():
    g = program_groups()
    first = [v[0] for v in g.values()]
    write_csv(DEST / "first.csv", first, freeze=True)
    print(Counter(z["public_small"] for z in first))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("action", choices=["preview", "freeze", "check", "report"])
    p.add_argument("--repeat", action="store_true")
    p.add_argument("--workers", type=int, default=6)
    a = p.parse_args()
    if a.action == "check":
        run(a.workers, a.repeat)
    elif a.action == "report":
        report()
    else:
        prepare(a.action == "preview")
