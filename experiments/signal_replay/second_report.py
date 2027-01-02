"""Paired sampling measurements on all failure visits, with the full new input panel.

Base, fresh and second always use the same original S visits. The second study
imports the fresh Repeat observations exactly once and adds three new prompts.
"""

import argparse
from collections import defaultdict
import os

import numpy as np

from diagnostics import SCORES, table, write_csv
from fresh_report import select
from legal_audit import execute
from resample import (
    FRESH_STREAMS,
    FRESH_MODES,
    MODES,
    SECOND,
    SECOND_MODES,
    STREAM,
    DESIGN,
    FRESH_DESIGN,
    SECOND_DESIGN,
)
from resample_report import collect, grade
from selection import read, save, sha
from small_train import inputs, DEST as ROOT, DESIGN as SMALL_PLAN
from train_small_audit import screen, SENSITIVITY

DEST = ROOT / "resampling"
MODES_BY_GROUP = {
    "base": (*MODES, "archive"),
    "fresh": FRESH_MODES,
    "second": ("repeat", *SECOND_MODES),
}
STUDIES = tuple(MODES_BY_GROUP)
RAW = {g: SCORES / ("resample" if g == "base" else g) for g in STUDIES}
PLANS = {"base": DESIGN, "fresh": FRESH_DESIGN, "second": SECOND_DESIGN}
CONTRASTS = {
    "base": {"omit-repeat": (-1, 1, 0)},
    "fresh": {
        "omit-repeat": (-1, 1, 0),
        "input-repeat": (-1, 0, 1),
        "omit-input": (0, 1, -1),
    },
    "second": {
        "both-repeat": (-1, 0, 1, 0),
        "advice-repeat": (-1, 1, 0, 0),
        "both_advice-both": (0, 0, -1, 1),
        "both_advice-advice": (0, -1, 0, 1),
        "both_advice-repeat": (-1, 0, 0, 1),
        "interaction": (1, -1, -1, 1),
    },
}
MEASURES = (
    "strict",
    "joint",
    "unsupported",
    "any_strict",
    "public",
    "expanded",
    "small",
    "intersection",
    "all_checks",
    "any_small",
)
COSTS = ("draws", "double_passes", "literal", "invalid", "cutoff", "length")
META = ("step", "id", "show", "stream", "covered", "direct")


def judgments(g, repeat):
    p = RAW[g] / ("judgments-repeat.csv" if repeat else "judgments.csv")
    return {r["program"]: r for r in table(p)}


def select_and_check(g, repeat, workers):
    path = DEST / g
    modes = MODES_BY_GROUP[g]
    if g == "base":
        selected, programs = collect()
        for r in selected:
            r["stream"] = STREAM
    else:
        selected, programs = select(second=g == "second")
    # Freeze all candidate identities and their order before executing tests.
    save(
        path / "design.json",
        dict(
            spec=sha(PLANS[g]),
            task_list=sha(RAW[g] / "selection.csv"),
            trajectory=sha(RAW[g] / "trajectory.json"),
            small=sha(ROOT / "frozen.json"),
            small_spec=sha(SMALL_PLAN),
            sensitivity=sha(SENSITIVITY),
            modes=list(modes),
            identities=len(programs),
            repeat_source=sha(DEST / "fresh/observations.csv")
            if g == "second"
            else None,
        ),
        freeze=True,
    )
    if g == "second":
        grade(
            selected,
            programs,
            workers,
            repeat,
            modes=SECOND_MODES,
            folder=SECOND,
            dest=RAW[g],
        )
    checks = judgments(g, repeat)
    assert checks.keys() == programs.keys()
    small_cases = inputs()
    assert all(r["id"] != "train706" for r in selected)
    print(
        "programs",
        len(checks),
        "small runs",
        sum(len(small_cases[k]) for k, v in programs.values()),
        flush=True,
    )
    small = execute(programs, small_cases, workers)
    suffix = "-repeat" if repeat else ""
    save(path / f"small{suffix}.json", small, freeze=True)
    if g == "second":
        baseline = [
            r
            for r in table(DEST / "fresh" / f"observations{suffix}.csv")
            if r["mode"] == "repeat"
        ]
        assert len(baseline) == len(selected)
    rows = []
    for i, r in enumerate(selected):
        key = {k: r[k] for k in META}
        for mode in modes:
            if g == "second" and mode == "repeat":
                a = baseline[i]
                assert all(a[k] == str(key[k]) for k in META)
                rows.append(
                    {
                        k: int(t)
                        if k
                        in (
                            *MEASURES,
                            *COSTS,
                            "step",
                            "show",
                            "stream",
                            "covered",
                            "direct",
                        )
                        else t
                        for k, t in a.items()
                    }
                )
                continue
            p = mode + "_"
            hits = r[p + "candidates"].split()
            h = r[p + "first"]
            assert (
                h == (hits[0] if hits else "") and len(hits) == r[p + "double_passes"]
            )
            assert all(checks[t]["id"] == r["id"] for t in hits)
            out = dict(
                **key,
                mode=mode,
                program=h,
                slot=r[p + "slot"],
                **{k: r[p + k] for k in COSTS},
            )
            out["joint"] = int(bool(h))
            for k in ("strict", "public", "expanded"):
                out[k] = int(checks[h][k]) if h else 0
            out["unsupported"] = out["joint"] - out["strict"]
            out["any_strict"] = int(any(int(checks[t]["strict"]) for t in hits))
            out["small"] = int(bool(h) and set(small[h]) == {"P"})
            out["intersection"] = out["small"] * out["strict"]
            out["all_checks"] = out["small"] * out["expanded"]
            out["any_small"] = int(
                any(int(checks[t]["strict"]) and set(small[t]) == {"P"} for t in hits)
            )
            assert (
                0
                <= out["all_checks"]
                <= out["expanded"]
                <= out["strict"]
                <= out["any_strict"]
                <= out["joint"]
            )
            assert (
                out["all_checks"]
                <= out["intersection"]
                <= out["any_small"]
                <= out["any_strict"]
            )
            rows.append(out)
    assert len(rows) == len(selected) * len(modes)
    write_csv(path / f"observations{suffix}.csv", rows, freeze=True)
    saved = dict(
        inputs=sha(path / "design.json"),
        observations=sha(path / f"observations{suffix}.csv"),
        small=sha(path / f"small{suffix}.json"),
        judgments=sha(RAW[g] / f"judgments{suffix}.csv"),
        tests=sum(
            len(r["tests"]) + len(r["generated_status"]) for r in checks.values()
        ),
        small_tests=sum(map(len, small.values())),
    )
    if repeat:
        before = read(path / "small.json")
        js = judgments(g, False)
        assert set(small) == set(before) == set(js)
        a, b = (table(path / f"observations{t}.csv") for t in ("", "-repeat"))
        saved.update(
            small_changed=[h for h in sorted(small) if small[h] != before[h]],
            judgments_changed=[h for h in sorted(js) if checks[h] != js[h]],
            values_changed=[
                i for i, (x, y) in enumerate(zip(a, b, strict=True)) if x != y
            ],
        )
    save(path / f"check{suffix}.json", saved, freeze=True)
    print(
        "checked",
        {k: v for k, v in saved.items() if isinstance(v, int) or k.endswith("changed")},
        flush=True,
    )


def load_rows(g, repeat=False):
    path = DEST / g
    suffix = "-repeat" if repeat else ""
    m = read(path / f"check{suffix}.json")
    d = read(path / "design.json")
    assert m["inputs"] == sha(path / "design.json") and d["spec"] == sha(PLANS[g])
    assert d["task_list"] == sha(RAW[g] / "selection.csv") and d["trajectory"] == sha(
        RAW[g] / "trajectory.json"
    )
    assert m["observations"] == sha(path / f"observations{suffix}.csv")
    assert m["small"] == sha(path / f"small{suffix}.json") and m["judgments"] == sha(
        RAW[g] / f"judgments{suffix}.csv"
    )
    rows = table(path / f"observations{suffix}.csv")
    for r in rows:
        for k in (*MEASURES, *COSTS, "step", "show", "stream", "covered", "direct"):
            r[k] = int(r[k])
    return rows


def summarize(g, rows):
    modes = MODES_BY_GROUP[g]
    streams = (STREAM,) if g == "base" else FRESH_STREAMS
    c = CONTRASTS[g]
    n = len(streams)
    assert len(rows) == 905 * len(modes) * n
    summary = []
    contrasts = []
    pooled = []
    risky = screen()
    strata = [
        ("all", rows),
        ("covered", [q for q in rows if q["covered"]]),
        ("absent", [q for q in rows if not q["covered"]]),
        ("direct", [q for q in rows if q["direct"] == 4]),
        ("other", [q for q in rows if q["direct"] < 4]),
        ("screened", [q for q in rows if q["id"] not in risky]),
    ]
    for name, data in strata:
        events = defaultdict(dict)
        for r in data:
            key = (r["step"], r["id"], r["show"])
            events[key][r["mode"], r["stream"]] = r
        assert len(data) == len(events) * len(modes) * n
        assert all(len(e) == n * len(modes) for e in events.values())
        tasks = sorted({k[1] for k in events})
        count = len(tasks)
        base = dict(stratum=name, events=len(events), tasks=count)
        for mode in modes:
            for stream in (*streams, "mean"):
                items = [
                    r
                    for r in data
                    if r["mode"] == mode and (stream == "mean" or r["stream"] == stream)
                ]
                multiplicity = len(items) // len(events)
                assert multiplicity == (n if stream == "mean" else 1)
                totals = {
                    k: sum(r[k] for r in items) / multiplicity
                    for k in (*MEASURES, *COSTS)
                }
                assert (
                    abs(totals["joint"] - totals["strict"] - totals["unsupported"])
                    < 1e-8
                )
                summary.append(dict(**base, mode=mode, stream=stream, **totals))
            first = [
                next((v[mode, s] for s in streams if v[mode, s]["joint"]), None)
                for v in events.values()
            ]
            grouped = dict(
                **base, mode=mode, answers_per_visit=(1 if mode == "archive" else n * 4)
            )
            for k in (
                "joint",
                "strict",
                "public",
                "expanded",
                "intersection",
                "all_checks",
            ):
                grouped[k] = sum(r[k] for r in first if r)
            for k in ("any_strict", "any_small"):
                grouped[k] = sum(
                    any(ev[mode, s][k] for s in streams) for ev in events.values()
                )
            assert (
                grouped["strict"] <= grouped["any_strict"]
                and grouped["intersection"] <= grouped["any_small"]
            )
            pooled.append(grouped)
        metrics = (*MEASURES, "length", "double_passes", "invalid", "cutoff", "literal")
        # Preserve visit weights. Three streams share one visit, and displays
        # from the same problem stay together in every bootstrap draw.
        raw = np.array(
            [
                [[e[m, s][k] for k in metrics] for m in modes]
                for e in events.values()
                for s in streams
            ]
        )
        delta = np.einsum("cm,imj->icj", np.array(list(c.values())), raw)
        assert np.array_equal(delta[:, :, 1], delta[:, :, 0] + delta[:, :, 2])
        delta = delta.reshape(len(events) * n, -1)
        tmap = {k: i for i, k in enumerate(tasks)}
        ix = [tmap[k[1]] for k in events for _ in streams]
        sums = np.zeros((count, delta.shape[1]))
        np.add.at(sums, ix, delta)
        sizes = np.bincount(ix)
        scale = np.tile([100 if k in MEASURES else 1 for k in metrics], len(c))
        rng = np.random.default_rng(42200)
        draws = []
        for _ in range(40):
            b = rng.integers(count, size=(500, count))
            mult = np.bincount(
                (b + count * np.arange(500)[:, None]).ravel(), minlength=500 * count
            ).reshape(500, count)
            draws.append((mult @ sums) * scale / (mult @ sizes)[:, None])
        lo, hi = np.percentile(np.vstack(draws), [2.5, 97.5], axis=0)
        for i, t in enumerate(c):
            for j, k in enumerate(metrics):
                f = i * len(metrics) + j
                z = delta[:, f]
                contrasts.append(
                    dict(
                        **base,
                        contrast=t,
                        metric=k,
                        unit="pp" if k in MEASURES else "per_group",
                        diff=z.sum() * scale[f] / len(z),
                        lo=lo[f],
                        hi=hi[f],
                        higher=int((z > 0).sum()),
                        lower=int((z < 0).sum()),
                        per_task=np.mean(sums[:, f] / sizes) * scale[f],
                    )
                )
    return summary, contrasts, pooled


def report(g):
    path = DEST / g
    for repeat in (False, True):
        result = summarize(g, load_rows(g, repeat))
        suffix = "-repeat" if repeat else ""
        for z, t in zip(("summary", "contrasts", "pooled"), result):
            write_csv(path / f"{z}{suffix}.csv", t, freeze=True)
        if not repeat:
            print(
                *[
                    (
                        r["mode"],
                        r["joint"],
                        r["strict"],
                        r["intersection"],
                        r["all_checks"],
                    )
                    for r in result[0]
                    if r["stratum"] == "all" and r["stream"] == "mean"
                ],
                sep="\n",
            )
            print(result[1][0])
            if g != "second":
                ref = {
                    (r["stratum"], r["mode"]): r
                    for r in table(RAW[g] / "summary.csv")
                    if r.get("stream", "mean") == "mean"
                }
                for r in result[0]:
                    if r["stream"] != "mean" or r["stratum"] not in (
                        "all",
                        "covered",
                        "absent",
                    ):
                        continue
                    w = ref[r["stratum"], r["mode"]]
                    assert all(
                        float(w[k]) == r[k]
                        for k in (
                            "strict",
                            "joint",
                            "expanded",
                            "public",
                            "any_strict",
                            *COSTS,
                        )
                    )
        else:
            print(
                "identical summaries",
                sha(path / "summary.csv") == sha(path / "summary-repeat.csv"),
            )


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("group", choices=STUDIES)
    cli.add_argument(
        "--action", choices=("check", "repeat", "report", "all"), default="all"
    )
    cli.add_argument("--workers", type=int, default=6)
    a = cli.parse_args()
    assert not os.environ["CUDA_VISIBLE_DEVICES"] and 1 <= a.workers <= 12
    (DEST / a.group).mkdir(parents=True, exist_ok=True)
    if a.action in ("check", "all"):
        select_and_check(a.group, False, a.workers)
    if a.action in ("repeat", "all"):
        select_and_check(a.group, True, a.workers)
    if a.action in ("report", "all"):
        report(a.group)
