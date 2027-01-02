"""Fixed-pool retrieval, draw and fallback rules. Training-only descriptive analysis."""

import argparse
from collections import defaultdict
from functools import lru_cache
from math import comb, fsum, isclose
from pathlib import Path

from diagnostics import RESULTS, SCORES, table, write_csv
from selection import read, save, sha

DESIGN = Path(__file__).resolve().parent / "protocol/BUDGET_zh.md"
DEST = RESULTS / "candidate-budget"
K = (1, 2, 4, 8, 12)
MODES = {
    "fresh": ("repeat", "input", "omit"),
    "second": ("advice", "both", "both_advice"),
}
RULES = ("archive", "draw", "archive_first", "draw_first")
AUDIT = ("intersection", "strict")
N = 12


@lru_cache(maxsize=None)
def chances(b, c, k, n=N):
    """Probabilities under a random ordered subset without replacement."""
    assert 0 <= c <= b <= n and 0 < k <= n
    d = comb(n, k)
    hit = (d - comb(n - b, k)) / d
    first = hit * c / b if b else 0.0
    any_pass = (d - comb(n - c, k)) / d
    positive = (d - comb(n - c, k) - comb(b, k) + comb(b - c, k)) / d
    assert 0 <= positive <= any_pass <= hit <= 1
    assert 0 <= first <= any_pass + 1e-12
    return hit, first, any_pass, positive


def event(r):
    return int(r["step"]), r["id"], int(r["show"])


def inputs(family):
    d = SCORES / family
    tests = RESULTS / "train-small/resampling" / family
    seal = read(tests / "check-repeat.json")
    records = table(d / "selection.csv")
    mark = read(tests / "design.json")
    assert sha(d / "selection.csv") == mark["task_list"]
    current = {
        event(r): r for r in table(RESULTS / "missing/current.csv") if r["model"] == "S"
    }
    stored = {
        (r["id"], int(r["show"])): r for r in table(RESULTS / "full-bank/first.csv")
    }
    assert len(current) == 905 and len(stored) == 420
    sizes = {
        r["id"]: int(r["small"])
        for r in table(RESULTS / "train-small/comparisons/inputs.csv")
    }
    assert all(sizes[q] for _, q, _ in current)
    draws = defaultdict(list)
    sample = {x["program"]: x for x in table(d / "judgments.csv")}
    small = read(tests / "small.json")
    second = {x["program"]: x for x in table(d / "judgments-repeat.csv")}
    small2 = read(tests / "small-repeat.json")
    assert set(sample) == set(small) == set(second) == set(small2)
    flipped = []
    for h, row in sample.items():
        assert len(small[h]) == sizes[row["id"]]
        if row["strict"] != second[h]["strict"] or (set(small[h]) == {"P"}) != (
            set(small2[h]) == {"P"}
        ):
            flipped.append(h)
    if flipped:
        raise ValueError(
            f"Report judgment sensitivity for {len(flipped)} changed candidates."
        )
    for r in records:
        draws[event(r)].append(r)
    assert current.keys() == draws.keys()
    rows = []
    for (i, q, v), stream in sorted(draws.items()):
        frame = current[i, q, v]
        assert len(stream) == 3 and {int(r["stream"]) for r in stream} == {
            842000000,
            942000000,
            1042000000,
        }
        history = stored.get((q, v))
        assert bool(history) == bool(int(frame["archive"]))
        for mode in MODES[family]:
            hashes = []
            for r in stream:
                assert int(r[mode + "_draws"]) == 4
                ids = r[mode + "_candidates"].split()
                assert len(ids) == int(r[mode + "_double_passes"])
                assert all(sample[h]["id"] == q for h in ids)
                hashes.extend(ids)
            orig = [int(sample[h]["strict"]) for h in hashes]
            validated = [
                int(sample[h]["strict"]) * int(set(small[h]) == {"P"}) for h in hashes
            ]
            rows.append(
                dict(
                    step=i,
                    id=q,
                    show=v,
                    mode=mode,
                    remaining=int(frame["remaining"]),
                    archive=int(bool(history)),
                    old_strict=int(history["strict"]) if history else 0,
                    old_intersection=int(history["intersection"]) if history else 0,
                    joint=len(hashes),
                    strict=sum(orig),
                    intersection=sum(validated),
                )
            )
    metadata = dict(
        design=sha(DESIGN),
        missing=sha(RESULTS / "missing/current.csv"),
        archive=sha(RESULTS / "full-bank/first.csv"),
        sampling=sha(d / "selection.csv"),
        check=sha(tests / "check.json"),
        repeat=sha(tests / "check-repeat.json"),
        changed=len(seal["values_changed"]),
        changed_primary=len(flipped),
    )
    return rows, metadata


def combine(record, k, metric):
    b, c = record["joint"], record[metric]
    a, g = record["archive"], record["old_" + metric]
    p, q, v, u = chances(b, c, k)
    union = a + (1 - a) * p
    hf = g + (1 - a) * q
    df = q + (1 - p) * g
    gain = (a - g) * q
    loss = g * (p - q)
    assert abs(df - hf - (gain - loss)) < 1e-10
    out = dict(
        archive_p=a,
        archive_q=g,
        draw_p=p,
        draw_q=q,
        archive_first_p=union,
        archive_first_q=hf,
        draw_first_p=union,
        draw_first_q=df,
        unsupported=p - q,
        any=v,
        positive=u,
        miss=v - q,
        overlap=v * g,
        new=v * (1 - g),
        old_only=g * (1 - v),
        oracle=g + (1 - g) * v,
        gain=gain,
        loss=loss,
    )
    assert all(-1e-12 <= value <= 1 + 1e-12 for value in out.values())
    return out


def lottery(others, cap=2):
    """Inclusion conditional on eligibility with an independent uniform priority order."""
    dist = [1.0]
    for p in others:
        assert 0 <= p <= 1
        old = dist
        dist = [0.0] * (len(old) + 1)
        for i, pr in enumerate(old):
            dist[i] += pr * (1 - p)
            dist[i + 1] += pr * p
    assert isclose(fsum(dist), 1.0, abs_tol=1e-12)
    return fsum(t * min(1.0, cap / (n + 1)) for n, t in enumerate(dist))


def batch(plans):
    weights = {}
    stats = {}
    for rule in RULES:
        p = [r[rule + "_p"] for r in plans]
        if rule == "draw_first":
            u = weights["archive_first"]
        else:
            u = [lottery(p[:i] + p[i + 1 :]) for i in range(len(p))]
        weights[rule] = u
        stats[rule + "_matches"] = fsum(x * y for x, y in zip(p, u, strict=True))
        stats[rule + "_verified"] = fsum(
            r[rule + "_q"] * y for r, y in zip(plans, u, strict=True)
        )
        assert (
            stats[rule + "_verified"] <= stats[rule + "_matches"] + 1e-12 <= 2.0 + 2e-12
        )
    for f in ("gain", "loss"):
        stats["switch_" + f] = fsum(
            t[f] * u for t, u in zip(plans, weights["draw_first"], strict=True)
        )
    a = weights["archive"]
    b = weights["archive_first"]
    stats["archive_displaced"] = fsum(
        t["archive_q"] * (v - u) for t, v, u in zip(plans, a, b, strict=True)
    )
    stats["absent_added"] = fsum(
        t["draw_q"] * (1 - t["archive_p"]) * u for t, u in zip(plans, b, strict=True)
    )
    assert stats["archive_displaced"] >= -1e-10
    assert (
        abs(
            stats["archive_first_verified"]
            - stats["archive_verified"]
            - stats["absent_added"]
            + stats["archive_displaced"]
        )
        < 1e-10
    )
    assert (
        abs(
            stats["draw_first_verified"]
            - stats["archive_first_verified"]
            - stats["switch_gain"]
            + stats["switch_loss"]
        )
        < 1e-10
    )
    return stats


def tally(items):
    return {f: fsum(t[f] for t in items) for f in items[0]}


def totals(data, family):
    frames = {
        "all": lambda r: True,
        "absent": lambda r: not r["archive"],
        "covered": lambda r: r["archive"],
        "remaining": lambda r: r["remaining"],
    }
    summary, detail, capped = [], [], []
    arrays = {}
    for mode in MODES[family]:
        group = [r for r in data if r["mode"] == mode]
        assert len(group) == 905
        for k in K:
            for metric in AUDIT:
                key = dict(mode=mode, k=k, metric=metric)
                info = [combine(r, k, metric) for r in group]
                for sub, fn in frames.items():
                    xs = [s for s, r in zip(info, group, strict=True) if fn(r)]
                    assert (
                        len(xs)
                        == dict(all=905, absent=778, covered=127, remaining=621)[sub]
                    )
                    summary.append(dict(**key, subset=sub, visits=len(xs), **tally(xs)))
                parts = defaultdict(list)
                for r, z in zip(group, info, strict=True):
                    parts[r["step"]].append(z)
                assert len(parts) == 100
                bystep = [batch(parts[i]) for i in range(301, 401)]
                detail.extend(
                    dict(**key, step=i, **t) for i, t in enumerate(bystep, 301)
                )
                capped.append(dict(**key, **tally(bystep)))
                if k in (4, 12):
                    for a, b in (
                        ("draw_q", "archive_q"),
                        ("any", "archive_q"),
                        ("draw_first_q", "archive_first_q"),
                        ("oracle", "archive_q"),
                        ("any", "draw_q"),
                    ):
                        arrays[mode, k, metric, a, b] = [s[a] - s[b] for s in info]
    return summary, detail, capped, arrays


def paired(ids, delta):
    """Within-question resampling for uncapped, event-weighted contrasts."""
    import numpy as np

    keys = sorted(set(ids))
    loc = {v: i for i, v in enumerate(keys)}
    n = len(keys)
    assert n == 213
    x = np.zeros((n, 1 + len(delta)))
    for i, vals in enumerate(zip(*delta.values(), strict=True)):
        j = loc[ids[i]]
        x[j, 0] += 1
        x[j, 1:] += vals
    rng = np.random.default_rng(42200)
    values = []
    for _ in range(40):
        selected = rng.integers(n, size=(500, n))
        block = (
            np.bincount(
                (selected + np.arange(500)[:, None] * n).ravel(), minlength=500 * n
            ).reshape(500, n)
            @ x
        )
        values.append(100 * block[:, 1:] / block[:, [0]])
    ci = np.percentile(np.vstack(values), [2.5, 97.5], axis=0)
    return [
        dict(
            mode=m,
            k=k,
            metric=metric,
            left=a,
            right=b,
            diff=100 * fsum(delta[m, k, metric, a, b]) / len(ids),
            lo=ci[0, j],
            hi=ci[1, j],
        )
        for j, (m, k, metric, a, b) in enumerate(delta)
    ]


def report(family):
    data, meta = inputs(family)
    summary, detail, capped, arrays = totals(data, family)
    contrasts = paired([r["id"] for r in data if r["mode"] == MODES[family][0]], arrays)
    outputs = {}
    for f, seq in (
        ("visits", data),
        ("summary", summary),
        ("steps", detail),
        ("slots", capped),
        ("contrasts", contrasts),
    ):
        path = DEST / family / (f + ".csv")
        write_csv(path, seq, freeze=True)
        outputs[f] = sha(path)
    save(DEST / family / "record.json", dict(inputs=meta, outputs=outputs), freeze=True)
    for row in capped:
        if row["metric"] == "intersection" and row["k"] in (4, 12):
            print(
                row["mode"], row["k"], *(round(row[r + "_verified"], 3) for r in RULES)
            )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("family", choices=tuple(MODES))
    report(p.parse_args().family)
