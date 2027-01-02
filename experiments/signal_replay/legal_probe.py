"""Reuse the frozen small cases only for prompts in the fixed A request set."""

import argparse
from collections import defaultdict
from statistics import mean

import numpy as np

from diagnostics import table, write_csv
from extended_checks import digest
from freeze import OUT, HERE
from legal_audit import frame, execute, read_cases, DEST as LEGAL
from paid_worker import extract
from diagnostics import SCORES, CONTRASTS
from selection import read, save, sha, records

DEST = SCORES / "small"
EXCLUDE = {"train2748", "train3928"}
METRICS = ("joint", "public", "strict", "small", "public_small", "intersection")


def key(r):
    return r["id"], int(r["show"])


def masked():
    keys = {key(r) for r in frame()}
    assert len(keys) == 126
    return keys


def probes():
    keys = masked()
    root = OUT / "probe"
    tags = {}
    requests = {}
    for m in "ASRT":
        folder = root / m
        proof = read(folder / "summary.json")
        for i in range(16):
            part = folder / f"part-{i}.jsonl"
            assert sha(part) == proof["files"][part.name]
            for r in records(part):
                k, v = r["id"].rsplit("-", 1)
                if (k, int(v)) not in keys:
                    continue
                src = extract(r)
                h = digest([k, src]) if src else ""
                if h:
                    requests[h] = (k, src)
                assert bool(src) == r["valid"]
                tags[m, k, int(v)] = h
    rows = []
    manifest = read(SCORES / "probe-manifest.json")
    assert sha(SCORES / "probe.csv") == manifest["files"]["probe.csv"]
    for r in table(SCORES / "probe.csv"):
        k, v = key(r)
        if (k, v) not in keys:
            continue
        assert r["stratum"] == "requested"
        h = tags[r["model"], k, v]
        rows.append(
            dict(
                model=r["model"],
                id=k,
                show=v,
                step="",
                program=h,
                **{m: int(r[m]) for m in ("public", "strict", "joint")},
            )
        )
    assert len(rows) == len(tags) == 4 * 126
    return rows, requests


def samples():
    from resample_report import collect, DEST as STUDY

    keys = masked()
    selected, programs = collect()
    observed = table(STUDY / "observations.csv")
    requests = {}
    rows = []
    assert not read(STUDY / "recheck.json")["changed"]
    for r, a in zip(observed, selected, strict=True):
        assert all(r[c] == str(t) for c, t in a.items())
        k, v = key(r)
        if (k, v) not in keys:
            continue
        assert int(r["covered"]) == 1
        for m in ("repeat", "omit", "archive"):
            h = r[m + "_first"]
            if h:
                assert programs[h][0] == k
                requests[h] = programs[h]
            rows.append(
                dict(
                    model=m,
                    id=k,
                    show=v,
                    step=int(r["step"]),
                    program=h,
                    **{
                        metric: int(r[m + "_" + metric])
                        for metric in ("public", "strict", "joint")
                    },
                )
            )
    assert len(rows) == 125 * 3 and len({key(r) for r in rows}) == 65
    return rows, requests


def grade(stage, repeat, workers):
    rows, requests = probes() if stage == "probe" else samples()
    cases = read_cases()
    reference = {r["program"]: r["statuses"] for r in table(LEGAL / "checks.csv")}
    statuses = execute(requests, cases, workers)
    for r in rows:
        h = r["program"]
        s = statuses[h] if h else ""
        assert len(s) == (len(cases[r["id"]]) if h else 0)
        if h in reference:
            assert reference[h] == s
        small = int(set(s) == {"P"})
        r.update(
            statuses=s,
            small=small,
            public_small=small * r["public"],
            intersection=small * r["strict"],
        )
        assert r["strict"] <= r["public"] <= r["joint"] <= int(bool(h))
    suffix = "-repeat" if repeat else ""
    path = DEST / f"{stage}{suffix}.csv"
    write_csv(path, rows, freeze=True)
    manifest = dict(
        protocol=sha(HERE / "protocol/VALIDITY_zh.md"),
        frozen=sha(LEGAL / "all/frozen.json"),
        programs=len(statuses),
        tests=sum(map(len, statuses.values())),
        observations=len(rows),
        output=sha(path),
    )
    if repeat:
        a = table(DEST / f"{stage}.csv")
        b = table(path)
        changed = [i for i, (p, q) in enumerate(zip(a, b, strict=True)) if p != q]
        manifest.update(changed=changed)
    save(DEST / f"{stage}{suffix}.json", manifest, freeze=True)
    print(
        stage,
        suffix,
        len(statuses),
        manifest["tests"],
        manifest.get("changed"),
        flush=True,
    )
    if repeat:
        assert not changed
        summarize(stage, rows)


def summary(group, rows, pairs):
    totals = []
    by_model = defaultdict(dict)
    for r in rows:
        k = (r["id"], r["show"], r["step"])
        by_model[r["model"]][k] = [r[m] for m in METRICS]
    keys = sorted(next(iter(by_model.values())))
    tasks = sorted({k[0] for k in keys})
    index = {t: i for i, t in enumerate(tasks)}
    idx = np.array([index[k[0]] for k in keys])
    weights = np.bincount(idx)
    by_task = {}
    for m, table_ in by_model.items():
        assert sorted(table_) == keys
        x = np.array([table_[k] for k in keys], int)
        a = np.zeros((len(tasks), len(METRICS)), int)
        np.add.at(a, idx, x)
        by_task[m] = a
        totals.append(
            dict(
                group=group,
                model=m,
                n=len(keys),
                prompts=len({k[:2] for k in keys}),
                tasks=len(tasks),
                **dict(zip(METRICS, x.sum(axis=0), strict=True)),
            )
        )
    assert len(keys) * len(by_model) == len(rows)
    diffs = np.hstack([by_task[a] - by_task[b] for a, b in pairs])
    n = len(tasks)
    rng = np.random.default_rng(42200)
    draws = []
    for _ in range(40):
        ids = rng.integers(n, size=(500, n))
        counts = np.bincount(
            (ids + n * np.arange(500)[:, None]).ravel(), minlength=n * 500
        ).reshape(500, n)
        draws.append((counts @ diffs) * 100 / (counts @ weights)[:, None])
    lo, hi = np.percentile(np.vstack(draws), [2.5, 97.5], axis=0)
    contrasts = []
    for j, (a, b) in enumerate(pairs):
        for i, m in enumerate(METRICS):
            k = j * len(METRICS) + i
            contrasts.append(
                dict(
                    group=group,
                    left=a,
                    right=b,
                    metric=m,
                    n=len(keys),
                    tasks=n,
                    diff=100 * diffs[:, k].sum() / len(keys),
                    lo=lo[k],
                    hi=hi[k],
                )
            )
    return totals, contrasts


def summarize(stage, rows):
    totals, contrasts = [], []
    pairs = CONTRASTS if stage == "probe" else [("omit", "repeat")]
    for name, g in (
        ("all", rows),
        ("exclude", [r for r in rows if r["id"] not in EXCLUDE]),
    ):
        a, b = summary(name, g, pairs)
        totals.extend(a)
        contrasts.extend(b)
    write_csv(DEST / f"{stage}-summary.csv", totals)
    write_csv(DEST / f"{stage}-contrasts.csv", contrasts)
    print(*[r for r in totals if r["group"] == "all"], sep="\n")
    print(contrasts[len(METRICS) - 1])


def local():
    """Post hoc sensitivity on pre-existing cases, no new model evaluation."""
    lookup = {key(r): r for r in table(LEGAL / "checks.csv")}
    rows = []
    for r in table(SCORES / "local-quality.csv"):
        if key(r) not in lookup:
            continue
        q = lookup[key(r)]
        assert r["program"] == q["program"] and r["strict"] == q["strict"]
        rows.append(
            {
                **{
                    k: r[k] for k in ("step", "id", "show", "program", "TR_history_gap")
                },
                **{
                    k: int(q[k])
                    for k in (
                        "public",
                        "strict",
                        "small",
                        "intersection",
                        "public_small",
                    )
                },
            }
        )
    totals = []
    for name, g in (
        ("all", rows),
        ("exclude", [r for r in rows if r["id"] not in EXCLUDE]),
    ):
        for metric in ("small", "intersection", "public_small"):
            for value in (1, 0):
                by = defaultdict(list)
                ids = set()
                for r in g:
                    if r[metric] == value:
                        by[r["step"]].append(float(r["TR_history_gap"]))
                        ids.add(r["id"])
                delta = list(map(mean, by.values()))
                totals.append(
                    dict(
                        group=name,
                        metric=metric,
                        pass_=value,
                        events=sum(map(len, by.values())),
                        tasks=len(ids),
                        steps=len(by),
                        positive=sum(x > 0 for x in delta),
                        mean=mean(delta),
                    )
                )
    write_csv(DEST / "local.csv", rows)
    write_csv(DEST / "local-summary.csv", totals)
    print("Events in the 126-prompt frame", len(rows))
    print(*totals[:4], sep="\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("stage", choices=("local", "resample", "probe"))
    p.add_argument("--workers", type=int, default=7)
    p.add_argument("--repeat", action="store_true")
    a = p.parse_args()
    DEST.mkdir(exist_ok=True, parents=True)
    if a.stage == "local":
        local()
    else:
        grade(a.stage, a.repeat, a.workers)
