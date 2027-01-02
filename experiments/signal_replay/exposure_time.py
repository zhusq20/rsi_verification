"""When does a uniformly chosen program start to recur in online samples?"""

import argparse
from collections import defaultdict, Counter
from itertools import groupby
import math

import numpy as np
from diagnostics import RESULTS, table, write_csv
from freeze import HERE
from selection import read, save, sha
from train_small_audit import screen
from uniform_exposure import DEST as SOURCE, key, ARCHIVE

DESIGN = HERE / "protocol/EXPOSURE_TIME_zh.md"
DEST = RESULTS / "uniform-timing"
LOG = RESULTS / "comparisons"
SMALL = RESULTS / "train-small/comparisons"
METRICS = (
    "same_code",
    "intersection",
    "strict",
    "joint",
    "old_good",
    "old_bad",
    "other_good",
    "stalled",
)
N_SIM = 200000
CELLS = ("R-S", "R", "S")
FRAMES = ("all", "verified", "failed", "screened")


def status(study, root, repeat):
    p = root / study / ("checks-repeat.csv" if repeat else "checks.csv")
    assert sha(p) == read(p.with_suffix(".json"))["results"]
    return {r["program"]: r for r in table(p)}


def outcomes(arm, bank, repeat):
    study = {"R": "RT", "S": "AS"}[arm]
    a, b = (status(study, root, repeat) for root in (LOG, SMALL))
    sizes = {r["id"]: int(r["public"]) for r in table(LOG / "inputs.csv")}
    lengths = {r["id"]: int(r["small"]) for r in table(SMALL / "inputs.csv")}
    path = LOG / study / "answers.csv"
    assert sha(path) == read(path.parent / "selection.json")["roster"]
    meta = read(SMALL / study / "selection.json")
    assert meta["roster"] == sha(path)
    result = {}
    rows = [r for r in table(path) if r["model"] == arm and key(r) in bank]
    for (s, q), chunk in groupby(rows, key=lambda r: (int(r["step"]), key(r))):
        g = list(chunk)
        assert [int(r["slot"]) for r in g] == [0, 1, 2, 3]
        hist = bank[q]
        k, show = q
        n = Counter()
        for r in g:
            h = r["program"]
            joint = int(r["joint"])
            same = int(h == hist["program"])
            if h:
                assert k == a[h]["id"] == b[h]["id"]
            strict = int(
                bool(joint)
                and a[h]["public"] == "P" * sizes[k]
                and a[h]["extra"] == "P" * 10
            )
            good = int(bool(strict) and b[h]["small"] == "P" * lengths[k])
            if same:
                assert (
                    joint
                    and int(hist["strict"]) == strict
                    and int(hist["intersection"]) == good
                )
            n.update(
                same_code=same,
                intersection=good,
                strict=strict,
                joint=joint,
                old_good=same * good,
                old_bad=same * (1 - good),
                other_good=(1 - same) * good,
                stalled=int(r["kind"] == "tie_rejected"),
            )
        assert n["stalled"] in (0, 4)
        assert (s, q) not in result
        result[s, q] = [n[k] for k in METRICS]
    assert len(result) == 1680 and all(
        t == 4 for t in Counter(q for s, q in result).values()
    )
    return result


def capture(repeat):
    bank = {key(r): r for r in table(ARCHIVE)}
    assert len(bank) == 420
    old = read(SOURCE / "audit.json")
    assert (
        sha(ARCHIVE) == old["archive"]
        and sha(SOURCE / "prompts.csv") == old["files"]["prompts"]
    )
    prompt = {key(r): r for r in table(SOURCE / "prompts.csv")}
    assert prompt.keys() == bank.keys()
    idx = {q: j for j, q in enumerate(sorted(bank))}
    flags = screen()
    left, right = [outcomes(m, bank, repeat) for m in "RS"]
    assert left.keys() == right.keys()
    count = Counter()
    result = []
    for s, q in sorted(left):
        k, v = q
        count[q] += 1
        steps = list(map(int, prompt[q]["steps"].split()))
        assert len(steps) == int(prompt[q]["times"])
        result.append(
            dict(
                step=s,
                id=k,
                show=v,
                qidx=idx[q],
                visit=count[q],
                verified=int(bank[q]["intersection"]),
                screened=int(k not in flags),
                times=len(steps),
                first=min(steps, default=401),
                last=max(steps, default=300),
                earlier=int(any(z < s for z in steps)),
                future=int(any(z >= s for z in steps)),
                **{"R_" + m: x for m, x in zip(METRICS, left[s, q], strict=True)},
                **{"S_" + m: x for m, x in zip(METRICS, right[s, q], strict=True)},
            )
        )
    return result


def probability(slot, times):
    return 1 - math.comb(100 - slot, times) / math.comb(100, times)


def design(rows, mode):
    t = np.array([r["step"] - 301 for r in rows])
    if mode == "order":
        p = np.array(
            [probability(int(s), r["times"]) for s, r in zip(t, rows, strict=True)]
        )
    else:
        p = 1 - (418 / 420) ** (t if mode == "earlier" else 100 - t)
    y = np.array([r["future" if mode == "future" else "earlier"] for r in rows])
    assert ((p >= 0) & (p <= 1)).all()
    assert (p[y == 1] > 0).all() and (p[y == 0] < 1).all()
    return p, y


def matrix(rows):
    r, s = [
        np.array([[z[m + "_" + a] for a in METRICS] for z in rows], dtype=int)
        for m in "RS"
    ]
    assert np.isin(r, [0, 1, 2, 3, 4]).all() and np.isin(s, [0, 1, 2, 3, 4]).all()
    y = np.hstack([r - s, r, s])
    masks = np.array(
        [[1, g["verified"], 1 - g["verified"], g["screened"]] for g in rows], int
    )
    meta = [(grp, model, m) for grp in FRAMES for model in CELLS for m in METRICS]
    return np.hstack([y * masks[:, [i]] for i in range(len(FRAMES))]), masks, meta


def describe(rows, mode):
    p, obs = design(rows, mode)
    x, masks, meta = matrix(rows)
    ids = sorted({r["id"] for r in rows})
    places = {k: i for i, k in enumerate(ids)}
    n = len(ids)
    assert n == 226
    indices = np.array([places[r["id"]] for r in rows])
    numer = np.zeros((n, x.shape[1]))
    denom = np.zeros((n, masks.shape[1]))
    np.add.at(numer, indices, (obs - p)[:, None] * (x / 4))
    np.add.at(denom, indices, (p * (1 - p))[:, None] * masks)
    group_ids = np.repeat(np.arange(len(FRAMES)), len(CELLS) * len(METRICS))
    den = denom.sum(axis=0)
    score = 100 * numer.sum(axis=0) / den[group_ids]
    rng = np.random.default_rng(42200)
    draws = []
    for _ in range(40):
        ix = rng.integers(n, size=(500, n))
        c = np.bincount(
            (ix + n * np.arange(500)[:, None]).ravel(), minlength=500 * n
        ).reshape(500, n)
        draws.append(100 * (c @ numer) / (c @ denom)[:, group_ids])
    lo, hi = np.percentile(np.vstack(draws), [2.5, 97.5], axis=0)
    results = []
    for j, (g, m, k) in enumerate(meta):
        i = group_ids[j]
        included = masks[:, i].astype(bool)
        result = dict(
            mode=mode,
            subset=g,
            model=m,
            metric=k,
            tasks=len(set(indices[included])),
            visits=int(included.sum()),
            selected=int(obs[included].sum()),
            weight=den[i],
            diff=score[j],
            lo=lo[j],
            hi=hi[j],
        )
        results.append(result)
    return results


def selector(rows):
    steps = defaultdict(list)
    indices = {key(r): r["qidx"] for r in rows}
    for r in table(SOURCE / "prompts.csv"):
        for step in r["steps"].split():
            steps[int(step)].append(indices[key(r)])
    a = np.array([steps[s] for s in range(301, 401)], dtype=np.int32)
    assert (
        a.shape == (100, 2) and (a[:, 0] != a[:, 1]).all() and len(np.unique(a)) == 165
    )
    return a


def uniform(rng, n):
    """Two distinct entries per step, independently across steps."""
    a = rng.integers(420, size=(n, 100), dtype=np.int32)
    b = rng.integers(419, size=(n, 100), dtype=np.int32)
    return np.stack((a, b + (b >= a)), axis=2)


def events(arr, idx, t, reverse=False):
    n = arr.shape[0]
    bounds = np.full((n, 420), -1 if reverse else 100, np.int32)
    op = np.maximum.at if reverse else np.minimum.at
    op(
        bounds,
        (np.arange(n)[:, None, None], arr),
        np.arange(100, dtype=np.int32)[None, :, None],
    )
    return (bounds[:, idx] >= t) if reverse else (bounds[:, idx] < t)


def permutations(rows, modes, reps, block=500):
    order = modes == ["order"]
    assert order or modes == ["earlier", "future"]
    idx = np.array([r["qidx"] for r in rows], dtype=np.int32)
    t = np.array([r["step"] - 301 for r in rows], dtype=np.int32)
    x, masks, meta = matrix(rows)
    x = np.ascontiguousarray(x, dtype=float)
    a = selector(rows)
    stats = {}
    for mode in modes:
        p, y = design(rows, mode)
        assert np.array_equal(events(a[None, :, :], idx, t, mode == "future")[0], y)
        stats[mode] = (p @ x, np.abs((y - p) @ x), np.zeros(x.shape[1], dtype=int))
    rng = np.random.default_rng(42201 if order else 42200)
    for start in range(0, reps, block):
        n = min(reps - start, block)
        if order:
            perm = rng.permuted(np.tile(np.arange(100), (n, 1)), axis=1)
            arr = a[perm]
        else:
            arr = uniform(rng, n)
        for mode in modes:
            z = events(arr, idx, t, mode == "future")
            center, limit, counts = stats[mode]
            counts += np.sum(
                np.abs(z.astype(float) @ x - center) >= limit - 1.0e-7, axis=0
            )
        if (start + n) % 25000 == 0:
            print(modes, start + n, "/", reps, flush=True)
    return {m: z[-1].tolist() for m, z in stats.items()}


def visits(rows):
    data = []
    for t in range(1, 5):
        for event in [0, 1]:
            g = [r for r in rows if r["visit"] == t and r["earlier"] == event]
            data.append(
                dict(
                    visit=t,
                    earlier=event,
                    n=len(g),
                    draws=4 * len(g),
                    **{
                        a + "_" + k: sum(r[a + "_" + k] for r in g)
                        for a in "RS"
                        for k in METRICS
                    },
                )
            )
    return data


def run(simulate):
    data = capture(False)
    repeat = capture(True)
    assert data == repeat
    write_csv(DEST / "visits.csv", data, freeze=True)
    write_csv(DEST / "counts.csv", visits(data), freeze=True)
    meta = dict(
        protocol=sha(DESIGN),
        source=sha(SOURCE / "audit.json"),
        inputs=sha(DEST / "visits.csv"),
        double=True,
    )
    save(DEST / "selected.json", meta, freeze=True)
    rows = {mode: describe(data, mode) for mode in ("earlier", "future", "order")}
    for mode, rset in rows.items():
        for r in rset:
            if r["subset"] == "all" and r["model"] == "R-S":
                print(
                    mode,
                    r["metric"],
                    *(round(r[k], 3) for k in ("diff", "lo", "hi")),
                    flush=True,
                )
    if not simulate:
        return
    results = []
    for modes in [["earlier", "future"], ["order"]]:
        dest = DEST / (modes[0] + "-tails.json")
        if not dest.exists():
            counts = permutations(data, modes, N_SIM)
            save(dest, dict(meta=meta, reps=N_SIM, counts=counts), freeze=True)
        check = read(dest)
        assert check["meta"] == meta and check["reps"] == N_SIM
        for mode in modes:
            for r, k in zip(rows[mode], check["counts"][mode], strict=True):
                results.append(
                    dict(**r, draws=N_SIM, at_least=k, sharp_p=(k + 1) / (N_SIM + 1))
                )
    write_csv(DEST / "contrasts.csv", results, freeze=True)
    for r in results:
        if r["subset"] == "all" and r["model"] == "R-S":
            print(r["mode"], r["metric"], r["at_least"], round(r["sharp_p"], 6))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--simulate", action="store_true")
    run(parser.parse_args().simulate)
