"""Exact design moments for timing diagnostics. Check against fresh independent draws."""

import argparse
import itertools
import math

import numpy as np
from diagnostics import table, write_csv
from exposure_time import DEST, METRICS, selector
from selection import read, sha, save

REPS = 100000


def uniform_moments(n, ids, lengths):
    """X=hit in a prefix. Covariance equals that of the complementary miss events."""
    q = 1 - 2 / n
    r = (n - 2) * (n - 3) / (n * (n - 1))
    short = np.minimum.outer(lengths, lengths)
    long = np.maximum.outer(lengths, lengths)
    miss = q**lengths
    both = r**short * q ** (long - short)
    joint = np.where(np.equal.outer(ids, ids), q**long, both)
    return 1 - miss, joint - np.outer(miss, miss)


def order_moments(n, ids, lengths, slots):
    """Permutation without replacement. A longer prefix must avoid one entry.

    Given that condition, all its slots fall outside the shorter prefix too.
    Only nonshared slots of the other entry still need to be avoided.
    """
    h = len(slots)
    a = np.zeros((n, h), int)
    a[slots, np.arange(h)[:, None]] = 1
    counts = a.sum(axis=1)
    shared = (a @ a.T)[np.ix_(ids, ids)]
    c = counts[ids]
    seen = c.max()
    avoid = np.zeros((seen + 1, h + 1, seen + 1))
    for removed in range(seen + 1):
        for L in range(h - removed + 1):
            for z in range(min(h - removed, seen) + 1):
                avoid[removed, L, z] = math.comb(h - removed - L, z) / math.comb(
                    h - removed, z
                )
    miss = avoid[0, lengths, c]
    ordered = miss[None, :] * avoid[c[None, :], lengths[:, None], c[:, None] - shared]
    joint = np.where(lengths[:, None] <= lengths[None, :], ordered, ordered.T)
    assert np.allclose(joint, joint.T)
    return 1 - miss, joint - np.outer(miss, miss)


def exhaustive():
    """Tiny populations cover repeated, disjoint, shared and unselected slots."""
    n = 5
    fixed = np.array([[0, 1], [1, 2], [0, 1], [2, 3]])
    h = len(fixed)
    ids = np.repeat(np.arange(n), h + 1)
    lengths = np.tile(np.arange(h + 1), n)
    for mode in ("uniform", "order"):
        if mode == "uniform":
            allocations = itertools.product(
                list(itertools.combinations(range(n), 2)), repeat=h
            )
            p, v = uniform_moments(n, ids, lengths)
        else:
            allocations = itertools.permutations(fixed.tolist())
            p, v = order_moments(n, ids, lengths, fixed)
        empirical = np.array(
            [
                [
                    int(any(k in row for row in sample[:t]))
                    for k, t in zip(ids, lengths, strict=True)
                ]
                for sample in allocations
            ]
        )
        assert np.max(np.abs(empirical.mean(axis=0) - p)) < 1.0e-12
        assert np.max(np.abs(np.cov(empirical, rowvar=False, ddof=0) - v)) < 1.0e-12


def check(draws):
    exhaustive()
    rows = [
        {k: v if k == "id" else int(v) for k, v in r.items()}
        for r in table(DEST / "visits.csv")
    ]
    assert sha(DEST / "visits.csv") == read(DEST / "selected.json")["inputs"]
    t = np.array([r["step"] - 301 for r in rows])
    idx = np.array([r["qidx"] for r in rows])
    a = selector(rows)
    effects = (
        np.array([[r["R_" + k] - r["S_" + k] for k in METRICS] for r in rows], float)
        / 4
    )
    log = {
        (r["mode"], r["metric"]): r
        for r in table(DEST / "contrasts.csv")
        if r["subset"] == "all" and r["model"] == "R-S"
    }
    queries = {}
    for mode in ("earlier", "future", "order"):
        length = t if mode != "future" else 100 - t
        if mode == "order":
            p, cov = order_moments(420, idx, length, a)
        else:
            p, cov = uniform_moments(420, idx, length)
        observed = np.array(
            [r["earlier" if mode != "future" else "future"] for r in rows]
        )
        assert np.allclose(np.diag(cov), p * (1 - p))
        den = np.trace(cov)
        truth = (observed - p) @ effects * 100 / den
        var = np.diag(effects.T @ cov @ effects) * (100 / den) ** 2
        assert (var > 0).all()
        for j, key in enumerate(METRICS):
            assert abs(float(log[mode, key]["diff"]) - truth[j]) < 1.0e-9
        queries[mode] = (p, den, truth, np.sqrt(var))
    del cov
    rng = np.random.default_rng(57963)
    # Independent simulator. Draw one integer for each of the 420*419 ordered pairs,
    # use different code to turn selected batches into first and last occurrence.
    acc = {k: [] for k in queries}
    for i in range(0, draws, 500):
        batch = min(draws - i, 500)
        ids = np.arange(batch)[:, None, None]
        order = np.argsort(rng.random((batch, 100)), axis=1)
        values = rng.integers(420 * 419, size=(batch, 100))
        x = values // 419
        y = (x + 1 + values % 419) % 420
        assert (x != y).all()
        raw = np.stack((x, y), axis=2)
        for slots, names in ((raw, ("earlier", "future")), (a[order], ("order",))):
            for mode in names:
                # Repeated assignments use the final write. A sentinel
                # identifies prompts with no selections.
                times = np.arange(100)
                if mode != "future":
                    times = times[::-1]
                arr = np.full((batch, 420), 100 if mode != "future" else -1)
                for j in times:
                    arr[ids[:, 0, :], slots[:, j, :]] = int(j)
                hits = (arr[:, idx] >= t) if mode == "future" else (arr[:, idx] < t)
                p, den, truth, sd = queries[mode]
                acc[mode].append(
                    (hits.astype(float) @ effects - p @ effects) * 100 / den
                )
    out = []
    for mode, z in acc.items():
        dist = np.vstack(z)
        p, den, truth, sd = queries[mode]
        shift = dist.mean(axis=0)
        actual = dist.std(axis=0, ddof=1)
        error = shift / sd * math.sqrt(draws)
        ratio = actual / sd
        print(
            mode,
            "largest mean deviation in SE",
            round(abs(error).max(), 4),
            "SD ratio",
            round(ratio.min(), 5),
            round(ratio.max(), 5),
            flush=True,
        )
        assert abs(error).max() < 7 and abs(ratio - 1).max() < max(
            0.025, 7 / math.sqrt(draws)
        )
        for j, key in enumerate(METRICS):
            tail = int(np.sum(abs(dist[:, j]) >= abs(truth[j]) - 1.0e-8))
            out.append(
                dict(
                    mode=mode,
                    metric=key,
                    observed=truth[j],
                    null_sd=sd[j],
                    simulations=draws,
                    mean=shift[j],
                    sim_sd=actual[j],
                    mean_se=error[j],
                    sd_ratio=ratio[j],
                    tail=tail,
                    sim_p=(1 + tail) / (draws + 1),
                )
            )
    if draws == REPS:
        f = DEST / "moments.csv"
        write_csv(f, out, freeze=True)
        save(
            DEST / "moments.json",
            dict(
                draws=draws,
                seed=57963,
                visits=sha(DEST / "visits.csv"),
                contrasts=sha(DEST / "contrasts.csv"),
                results=sha(f),
            ),
            freeze=True,
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--draws", type=int, default=REPS)
    check(parser.parse_args().draws)
