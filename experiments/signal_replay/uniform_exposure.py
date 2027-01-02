"""Randomization diagnostics for the fixed, uniformly allocated replay run.

This is a test of a sharp allocation null under an idealized permutation design.
It does not posit independent outcomes or a lack of interference across prompts.
"""

import argparse
from collections import Counter, defaultdict
from functools import lru_cache
import math
import random

import numpy as np

from diagnostics import RESULTS, SCORES, table, write_csv
from freeze import HERE, OUT, SEED
from selection import read, save, sha

DESIGN = HERE / "protocol/EXPOSURE_zh.md"
DEST = RESULTS / "uniform-exposure"
PROBE = RESULTS / "train-small/probe/ASRT/scores.csv"
ARCHIVE = RESULTS / "full-bank/first.csv"
REPLAY = SCORES / "replays.csv"
SLOTS = SCORES / "slot-membership.csv"
METRICS = (
    "same_code",
    "intersection",
    "strict",
    "public",
    "extra10",
    "joint",
    "small",
    "invalid",
    "cutoff",
    "literal",
    "old_bad",
    "old_good",
    "other_good",
)
CONTRASTS = ("R-S", "A", "S", "R", "R-A")
PRIMARY = METRICS[:2]


def key(r):
    return r["id"], int(r["show"])


@lru_cache(1024)
def comb(n, k):
    return math.comb(n, k)


@lru_cache(None)
def allocation_tail(neg, zero, pos, slots, observed):
    """Count subsets at least as far from the finite-population mean, in either direction."""
    n = neg + zero + pos
    assert min(neg, zero, pos) >= 0 and 0 < slots < n
    threshold = abs(n * observed - slots * (pos - neg))
    den = comb(n, slots)
    numerator = mass = 0
    for minus in range(max(0, slots - pos - zero), min(neg, slots) + 1):
        for plus in range(max(0, slots - minus - zero), min(pos, slots - minus) + 1):
            w = comb(neg, minus) * comb(pos, plus) * comb(zero, slots - minus - plus)
            if abs((plus - minus) * n - slots * (pos - neg)) >= threshold:
                numerator += w
            mass += w
    assert mass == den and 0 < numerator <= den
    return numerator / den


def sign_tail(signed):
    """All equally likely orientations of the discordant display pairs."""
    pmf = Counter({0: 1})
    for t in signed:
        assert abs(t) <= 2
        q = Counter()
        for k, n in pmf.items():
            q[k + t] += n
            q[k - t] += n
        pmf = q
    assert sum(pmf.values()) == 2 ** len(signed)
    threshold = abs(sum(signed))
    return sum(n for k, n in pmf.items() if abs(k) >= threshold) / 2 ** len(signed)


def source(check_raw):
    assert SEED == 42 and sha(PROBE) == read(PROBE.with_suffix(".json"))["file"]
    bank = {key(r): r for r in table(ARCHIVE)}
    assert len(bank) == 420
    slots = defaultdict(set)
    for r in table(SLOTS):
        if r["partition"] != "T_only":
            assert bank[key(r)]["program"] == r["program"]
            slots[int(r["step"])].add(key(r))
    logged = defaultdict(list)
    for r in table(REPLAY):
        if r["model"] == "R":
            before = bank[key(r)]
            assert before["step"] == r["source_step"] and before["slot"] == r["slot"]
            logged[int(r["step"])].append(key(r))
    steps = defaultdict(list)
    for step in range(301, 401):
        perm = sorted(bank)
        random.Random(f"replay-v1/42/{step}").shuffle(perm)
        assert perm[:2] == logged[step] and set(perm[:2]) == slots[step]
        if check_raw:
            actual = read(OUT / f"R/step-{step}.json")["replay"]["selected"]
            assert [key(r) for r in actual] == perm[:2]
        for q in perm[:2]:
            steps[q].append(step)
    assert len(steps) == 165 and sum(map(len, steps.values())) == 200
    data = {}
    for r in table(PROBE):
        q = key(r)
        if q not in bank or r["model"] == "T":
            continue
        h = bank[q]
        assert int(r["same_code"]) == int(r["program"] == h["program"])
        old = int(h["intersection"])
        same = int(r["same_code"])
        good = int(r["intersection"])
        if same:
            assert old == good
        r.update(
            old_bad=same * (1 - old), old_good=same * good, other_good=(1 - same) * good
        )
        data[r["model"], q] = [int(r[k]) for k in METRICS]
    assert len(data) == 1260
    rows = []
    for q in sorted(bank):
        h = bank[q]
        used = steps.get(q, [])
        r = dict(
            id=q[0],
            show=q[1],
            archive=h["program"],
            verified=int(h["intersection"]),
            times=len(used),
            exposed=int(bool(used)),
            steps=" ".join(map(str, used)),
        )
        for m in "ASR":
            r.update({m + "_" + k: z for k, z in zip(METRICS, data[m, q], strict=True)})
            assert r[m + "_same_code"] == r[m + "_old_bad"] + r[m + "_old_good"]
            assert r[m + "_intersection"] == r[m + "_old_good"] + r[m + "_other_good"]
        rows.append(r)
    return rows


def variables(rows):
    x = {
        k: np.array([[r[k + "_" + m] for m in METRICS] for r in rows], int)
        for k in "ARS"
    }
    x["R-A"] = x["R"] - x["A"]
    x["R-S"] = x["R"] - x["S"]
    return np.concatenate([x[k] for k in CONTRASTS], axis=1)


def columns():
    return [(a, b) for a in CONTRASTS for b in METRICS]


def bootstrap(n, fn):
    rng = np.random.default_rng(42200)
    groups = []
    for _ in range(40):
        idx = rng.integers(n, size=(500, n))
        c = np.bincount(
            (idx + n * np.arange(500)[:, None]).ravel(), minlength=500 * n
        ).reshape(500, n)
        groups.append(fn(c))
    return np.percentile(100 * np.vstack(groups), [2.5, 97.5], axis=0)


def exposure(rows, label):
    keys = sorted({r["id"] for r in rows})
    n = len(keys)
    ix = {k: i for i, k in enumerate(keys)}
    x = variables(rows)
    e = np.array([r["exposed"] for r in rows], int)
    totals = np.zeros((n, 2, x.shape[1]))
    counts = np.zeros((n, 2))
    for i, r in enumerate(rows):
        j = ix[r["id"]]
        totals[j, e[i]] += x[i]
        counts[j, e[i]] += 1

    def statistic(c):
        w = c @ counts
        assert np.all(w > 0)
        return c @ totals[:, 1, :] / w[:, 1, None] - c @ totals[:, 0, :] / w[:, 0, None]

    diff = 100 * statistic(np.ones((1, n)))[0]
    lo, hi = bootstrap(n, statistic)
    results = []
    for j, (contrast, metric) in enumerate(columns()):
        t = x[:, j]
        s = int(t[e == 1].sum())
        v = int(t[e == 0].sum())
        slots = int(e.sum())
        p = allocation_tail(
            int((t < 0).sum()), int((t == 0).sum()), int((t > 0).sum()), slots, s
        )
        terms = {}
        for z, tag in [(1, "selected"), (0, "unselected")]:
            m = t[e == z]
            terms.update(
                {
                    f"{tag}_positive": int((m > 0).sum()),
                    f"{tag}_negative": int((m < 0).sum()),
                }
            )
        results.append(
            dict(
                group=label,
                contrast=contrast,
                metric=metric,
                questions=n,
                selected=slots,
                remaining=len(t) - slots,
                selected_sum=s,
                remaining_sum=v,
                **terms,
                diff=diff[j],
                lo=lo[j],
                hi=hi[j],
                sharp_p=p,
                holm_p="",
            )
        )
    if label == "all":
        tests = sorted(
            [r for r in results if r["contrast"] == "R-S" and r["metric"] in PRIMARY],
            key=lambda r: r["sharp_p"],
        )
        assert len(tests) == 2
        tests[0]["holm_p"] = min(1, tests[0]["sharp_p"] * 2)
        tests[1]["holm_p"] = max(tests[0]["holm_p"], tests[1]["sharp_p"])
    return results


def pair_summary(rows, distinct=False):
    by = defaultdict(list)
    for r in rows:
        by[r["id"]].append(r)
    matched = []
    for k, g in by.items():
        if len(g) != 2 or sum(r["exposed"] for r in g) != 1:
            continue
        if distinct and g[0]["archive"] == g[1]["archive"]:
            continue
        a, b = sorted(g, key=lambda r: -r["exposed"])
        matched.append((a, b))
    n = len(matched)
    a = variables([r for r, z in matched])
    b = variables([z for r, z in matched])
    change = a - b
    lo, hi = bootstrap(n, lambda c: c @ change / n)
    values, pairs = [], []
    for j, (contrast, metric) in enumerate(columns()):
        x = change[:, j]
        p = sign_tail(x.tolist())
        common = dict(distinct=int(distinct), contrast=contrast, metric=metric)
        values.append(
            dict(
                **common,
                n=n,
                selected_sum=a[:, j].sum(),
                remaining_sum=b[:, j].sum(),
                higher=int((x > 0).sum()),
                lower=int((x < 0).sum()),
                diff=x.mean() * 100,
                lo=lo[j],
                hi=hi[j],
                sharp_p=p,
            )
        )
        for i, (r, z) in enumerate(matched):
            pairs.append(
                dict(
                    **common,
                    id=r["id"],
                    selected_show=r["show"],
                    unselected_show=z["show"],
                    selected=a[i, j],
                    unselected=b[i, j],
                    diff=x[i],
                )
            )
    return values, pairs


def report(check_raw):
    rows = source(check_raw)
    vals = []
    for label, subset in (
        ("all", rows),
        ("verified", [r for r in rows if r["verified"]]),
        ("failed", [r for r in rows if not r["verified"]]),
    ):
        vals.extend(exposure(subset, label))
    dose = []
    for k in (0, 1, 2):
        sub = [r for r in rows if min(r["times"], 2) == k]
        dose.append(
            dict(
                count=k,
                prompts=len(sub),
                tasks=len({r["id"] for r in sub}),
                verified=sum(r["verified"] for r in sub),
                **{
                    m + "_" + metric: sum(r[m + "_" + metric] for r in sub)
                    for m in "ASR"
                    for metric in METRICS
                },
            )
        )
    comp, pairs = pair_summary(rows)
    d, g = pair_summary(rows, True)
    comp.extend(d)
    pairs.extend(g)
    paths = {}
    for name, data in [
        ("prompts", rows),
        ("contrasts", vals),
        ("dose", dose),
        ("within", comp),
        ("pairs", pairs),
    ]:
        f = DEST / (name + ".csv")
        write_csv(f, data, freeze=True)
        paths[name] = sha(f)
    save(
        DEST / "audit.json",
        dict(
            design=sha(DESIGN),
            outcomes=sha(PROBE),
            archive=sha(ARCHIVE),
            slots=sha(SLOTS),
            training=sha(REPLAY),
            files=paths,
        ),
        freeze=True,
    )
    for r in vals + comp:
        if r["contrast"] == "R-S" and r["metric"] in (
            "same_code",
            "intersection",
            "old_good",
            "old_bad",
            "other_good",
            "joint",
        ):
            print(
                r.get("group", r.get("distinct")),
                r["metric"],
                r.get("n", r.get("selected")),
                r["selected_sum"],
                r["remaining_sum"],
                *(round(r[k], 3) for k in ("diff", "lo", "hi")),
                f"{r['sharp_p']:.4g}",
            )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--without-raw", action="store_true")
    report(not p.parse_args().without_raw)
