"""Distribution of jointly changing overall archive passes and passes missing from a reference."""

from collections import Counter, defaultdict
from functools import lru_cache
from math import comb

import numpy as np
from diagnostics import table, write_csv
from freeze import HERE
from incremental import DEST, data, trajectory, key
from selection import FIRST, LAST, QUOTA, save, sha
from slot_audit import hg, pmfs

SPEC = HERE / "protocol/SELECTOR_REFERENCE_zh.md"
OUT = DEST / "reference"


@lru_cache(None)
def sample(counts, b):
    """Three cells ordered as failing, both pass, only the archive passes."""
    x, y, z = counts
    n = sum(counts)
    assert min(counts) >= 0 and 0 <= b <= n
    return {
        (p + q, q): comb(y, p) * comb(z, q) * comb(x, b - p - q) / comb(n, b)
        for p in range(min(b, y) + 1)
        for q in range(min(b - p, z) + 1)
        if b - p - q <= x
    }


@lru_cache(None)
def step_law(positive, negative, quota=QUOTA):
    """Project a shared permutation onto eligibility and two independent in-set orders."""
    k = sum(positive)
    n = k + sum(negative)
    delta = Counter()
    for w, prob in hg(n, k, quota):
        swaps = min(k, quota) - w
        for (u, v), p in sample(positive, swaps).items():
            for (x, y), q in sample(negative, swaps).items():
                delta[u - x, v - y] += prob * p * q
    assert abs(sum(delta.values()) - 1) < 1.0e-12
    return delta


def distribution(labels, events):
    def size(group):
        c = Counter(labels[k] for k in group)
        return tuple(c[i] for i in range(3))

    # The outer dimensions track [-2t,2t]. Shift and add only nonzero entries.
    mass = np.ones((1, 1))
    for t in range(FIRST, LAST + 1):
        e = events[t]
        out = np.zeros((len(mass) + 2 * QUOTA,) * 2)
        for (x, y), p in step_law(size(e), size(labels.keys() - e)).items():
            a = x + QUOTA
            b = y + QUOTA
            out[a : a + len(mass), b : b + len(mass)] += mass * p
        mass = out
    assert abs(mass.sum() - 1) < 1.0e-12
    for axis, limit in ((1, 1), (0, 2)):
        previously = pmfs({q: int(c >= limit) for q, c in labels.items()}, events)[
            "difference"
        ]
        assert np.max(np.abs(previously - mass.sum(axis=axis))) < 1e-12
    return mass / mass.sum()


def stats(mass, observed):
    n = len(mass) // 2
    g = np.arange(-n, n + 1)
    p = mass.sum(axis=1)
    q = mass.sum(axis=0)
    u, v = g @ p, g @ q
    a, b = [np.sqrt((g - x) ** 2 @ w) for x, w in [(u, p), (v, q)]]
    cov = (g - u) @ mass @ (g - v)
    x, y = observed
    signs = {
        (i, j): float(mass[np.ix_(np.sign(g) == i, np.sign(g) == j)].sum())
        for i in (-1, 0, 1)
        for j in (-1, 0, 1)
    }
    result = dict(
        gross=x,
        additional=y,
        shared=x - y,
        mean_gross=u,
        mean_additional=v,
        mean_shared=u - v,
        sd_gross=a,
        sd_additional=b,
        sd_shared=np.sqrt(a * a + b * b - 2 * cov),
        corr=cov / (a * b) if a * b > 0 else "",
        mass_at_observed=mass[x + n, y + n],
        negative_gross=float(p[g < 0].sum()),
        positive_additional=float(q[g > 0].sum()),
        zero_additional=float(q[g == 0].sum()),
        opposite=signs[-1, 1],
        cond_positive=signs[-1, 1] / p[g < 0].sum() if p[g < 0].sum() > 0 else "",
    )
    for name, val in [("gross", p), ("additional", q)]:
        pts = g[np.searchsorted(val.cumsum(), [0.025, 0.5, 0.975])]
        for suffix, z in zip(("025", "500", "975"), pts, strict=True):
            result[name + "_" + suffix] = int(z)
    return result, signs


def analyze():
    bank, refs = data()
    existing = {
        (r["trajectory"], r["reference"], r["audit"], r["weights"], r["metric"]): r
        for r in table(DEST / "contrasts.csv")
    }
    audits = []
    opposites = []
    laws = []
    for m in "ASRT":
        eg = defaultdict(set)
        for e in table(trajectory(m) / "events.csv"):
            if int(e["covered"]):
                eg[int(e["step"])].add(key(e))
        for a in "AS":
            for test in ("strict", "intersection"):
                labels = {
                    k: 0 if not int(r[test]) else 1 if int(refs[a, k][test]) else 2
                    for k, r in bank.items()
                }
                measured = [
                    int(float(existing[m, a, test, "draw", f]["count_gap"]))
                    for f in ("history", "new")
                ]
                mass = distribution(labels, eg)
                detail, signs = stats(mass, measured)
                assert detail["mass_at_observed"] > 0
                for field, v in [
                    ("history", "gross"),
                    ("new", "additional"),
                    ("shared", "shared"),
                ]:
                    assert (
                        abs(
                            detail["mean_" + v]
                            - float(
                                existing[m, a, test, "expected", field]["count_gap"]
                            )
                        )
                        < 1e-9
                    )
                k = dict(trajectory=m, reference=a, audit=test)
                audits.append(dict(**k, **detail))
                opposites.extend(
                    dict(**k, gross=i, additional=j, probability=p)
                    for (i, j), p in signs.items()
                )
                if test == "strict" and a == "A":
                    print(m, detail)
                if m == "T" and test == "strict" and a == "A":
                    for i, j in zip(*np.nonzero(mass > 0), strict=True):
                        laws.append(
                            dict(
                                gross=i - len(mass) // 2,
                                additional=j - len(mass) // 2,
                                probability=mass[i, j],
                            )
                        )
    outputs = dict(summary=audits, signs=opposites, joint=laws)
    for k, xs in outputs.items():
        write_csv(OUT / (k + ".csv"), xs)
    save(
        OUT / "meta.json",
        dict(
            protocol=sha(SPEC),
            inputs=sha(DEST / "audit.json"),
            files={k: sha(OUT / (k + ".csv")) for k in outputs},
        ),
    )


if __name__ == "__main__":
    analyze()
