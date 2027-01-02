"""Greedy training-prompt probes for the complete 420-prompt archive.

A single program is run once per input per pass, including when it occurs
in both displays or under different training rules. Invalid outputs fail.
"""

import argparse
from collections import Counter, defaultdict

from bank_extended import DEST, DESIGN, inputs
from diagnostics import table, write_csv, CONTRASTS, SCORES
from extended_checks import digest
from freeze import OUT, HERE
from legal_audit import execute
from legal_probe import key, summary, METRICS, DEST as SUBSET
from paid_worker import extract
from selection import read, save, sha, records

EXTRA = HERE / "protocol/PROBE_PAIR_zh.md"


def source():
    audit = {key(r): r for r in table(DEST / "audit.csv")}
    assert len(audit) == 420 and len({k for k, v in audit}) == 226
    manifest = read(SCORES / "probe-manifest.json")
    assert sha(SCORES / "probe.csv") == manifest["files"]["probe.csv"]
    rows = {}
    for r in table(SCORES / "probe.csv"):
        k, v = key(r)
        if (k, v) not in audit:
            assert r["stratum"] == "absent"
            continue
        rows[r["model"], k, v] = r
    tags = []
    programs = {}
    for m in "ASRT":
        folder = OUT / "probe" / m
        proof = read(folder / "summary.json")
        assert sha(folder / "summary.json") == manifest["models"][m]["summary_sha"]
        for i in range(16):
            part = folder / f"part-{i}.jsonl"
            assert sha(part) == proof["files"][part.name]
            for z in records(part):
                k, j = z["id"].rsplit("-", 1)
                v = int(j)
                if (k, v) not in audit:
                    continue
                r = rows.pop((m, k, v))
                src = extract(z)
                h = digest([k, src]) if src else ""
                if h:
                    programs[h] = (k, src)
                assert bool(src) == z["valid"] == bool(1 - int(r["invalid"]))
                a = audit[k, v]
                assert int(a["program"] == h) == int(r["same_code"])
                tags.append(
                    dict(
                        model=m,
                        id=k,
                        show=v,
                        stratum=r["stratum"],
                        prior=int(a["public_small"]),
                        step="",
                        program=h,
                        **{
                            i: int(r[i])
                            for i in ("invalid", "joint", "public", "strict")
                        },
                    )
                )
    assert len(tags) == 1680 and not rows
    return tags, programs


def subsets(rows):
    yield "bank", rows
    for name in ("requested", "other_archived"):
        yield name, [r for r in rows if r["stratum"] == name]
    for v in (0, 1):
        yield f"show_{v}", [r for r in rows if r["show"] == v]
        for tag, g in (
            ("bank", rows),
            ("requested", [r for r in rows if r["stratum"] == "requested"]),
        ):
            yield f"{tag}_prior_{v}", [r for r in g if r["prior"] == v]
    by_task = defaultdict(dict)
    for r in rows:
        by_task[r["model"], r["id"]][r["show"]] = r
    assert Counter(map(len, by_task.values())) == {2: 4 * 194, 1: 4 * 32}
    both = []
    for (m, k), vs in by_task.items():
        if len(vs) == 2:
            both.append(
                dict(
                    model=m,
                    id=k,
                    step="",
                    show=-1,
                    **{q: vs[0][q] * vs[1][q] for q in METRICS},
                )
            )
    yield "both_displays", both


def report(rows):
    totals, contrasts = [], []
    for name, g in subsets(rows):
        a, b = summary(name, g, CONTRASTS)
        totals.extend(a)
        contrasts.extend(b)
        if name in ("bank", "requested", "both_displays"):
            print(
                name,
                [
                    (
                        r["model"],
                        r["n"],
                        r["strict"],
                        r["public_small"],
                        r["intersection"],
                    )
                    for r in a
                ],
            )
    write_csv(DEST / "probe-summary.csv", totals, freeze=True)
    write_csv(DEST / "probe-contrasts.csv", contrasts, freeze=True)


def grade(workers, repeat):
    cases = inputs()
    rows, requests = source()
    print(
        "Programs",
        len(requests),
        "runs",
        sum(len(cases[t]) for t, _ in requests.values()),
        flush=True,
    )
    statuses = execute(requests, cases, workers)
    hist = {r["program"]: r["statuses"] for r in table(DEST / "checks.csv")}
    narrow = {(r["model"], *key(r)): r for r in table(SUBSET / "probe.csv")}
    assert len(narrow) == 4 * 126
    prior_changed = []
    requested_changed = []
    for r in rows:
        h = r["program"]
        s = statuses[h] if h else ""
        assert len(s) == (len(cases[r["id"]]) if h else 0)
        small = int(set(s) == {"P"})
        r.update(
            statuses=s,
            small=small,
            public_small=small * r["public"],
            intersection=small * r["strict"],
        )
        assert r["strict"] <= r["public"] <= r["joint"] <= int(bool(h))
        if h in hist and hist[h] != s:
            prior_changed.append(h)
        if r["stratum"] == "requested":
            b = narrow.pop((r["model"], *key(r)))
            assert b["program"] == h
            if b["statuses"] != s:
                requested_changed.append(h)
    assert not narrow
    suffix = "-repeat" if repeat else ""
    stem = f"probe{suffix}"
    path = DEST / f"{stem}.csv"
    write_csv(path, rows, freeze=True)
    manifest = dict(
        full=sha(DESIGN),
        paired=sha(EXTRA),
        frozen=sha(DEST / "frozen.json"),
        original=sha(SCORES / "probe-manifest.json"),
        programs=len(statuses),
        tests=sum(map(len, statuses.values())),
        cases=sha(path),
        history_overlap=len(statuses.keys() & hist.keys()),
        history_changed=sorted(set(prior_changed)),
        requested_changed=sorted(set(requested_changed)),
    )
    if repeat:
        first = table(DEST / "probe.csv")
        manifest["changed"] = [
            j for j, (a, b) in enumerate(zip(first, table(path), strict=True)) if a != b
        ]
    save(DEST / f"{stem}.json", manifest, freeze=True)
    print(
        stem,
        manifest["history_overlap"],
        manifest["history_changed"],
        manifest["requested_changed"],
        manifest.get("changed"),
    )
    if repeat:
        assert not manifest["changed"] and not requested_changed and not prior_changed
        report(rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--workers", type=int, default=7)
    p.add_argument("--repeat", action="store_true")
    args = p.parse_args()
    grade(args.workers, args.repeat)
