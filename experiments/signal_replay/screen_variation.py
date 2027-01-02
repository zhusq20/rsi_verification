"""Exact mean and variance over draws of two additional tests per question.

A displayed version keeps its first passing submission. All visits to a
question share one of 45 pairs, including visits using the other display.
Integrate out uniform selection among qualified matches before computing
moments. This is a distribution over test choices on a fixed trace.
"""

from collections import Counter
from itertools import combinations
from math import isclose, lcm, sqrt

import numpy as np

from bank_extended import inputs, program_groups
from codecontests_source import panels
from diagnostics import table, write_csv
from freeze import HERE
from screen_budget import DEST, batches
from selection import save, sha

PLAN = HERE / "protocol/SCREEN_VARIATION_zh.md"
PAIRS = tuple(combinations(range(10), 2))
CAPS = np.arange(1, 9)
SCALE = lcm(*range(1, 9))
N = 100_000
SEED = 42200


def test_options(records):
    return tuple(
        next(
            (
                1 + int(r["public_small"])
                for r in records
                if r["tests"][i] == "P" and r["tests"][j] == "P"
            ),
            0,
        )
        for i, j in PAIRS
    )


def check_absence(keys):
    qs = panels()
    small = inputs()
    tasks = {k for k, j in keys}
    for k in tasks:
        q = qs[k][1]
        screen = {" ".join(x.split()) for x, y in q["hidden"]}
        external = {" ".join(x.split()) for x, y in q["examples"] + small[k]}
        assert len(q["hidden"]) == 10 and not screen & external
    assert len(tasks) == 87
    return sorted(tasks)


def pair_mass(a, b, options):
    """Joint integer histogram of (available, passing) counts for two steps."""
    x = dict(a)
    y = dict(b)
    assert len(x) == len(a) and len(y) == len(b)
    acc = Counter({(0, 0, 0, 0): 1})
    for k in sorted(x.keys() | y.keys()):
        base = next(iter(options.values()))
        absent = (0,) * len(base)
        left = options[k, x[k]] if k in x else absent
        right = options[k, y[k]] if k in y else absent
        changes = Counter(
            (p > 0, p == 2, q > 0, q == 2) for p, q in zip(left, right, strict=True)
        )
        new = Counter()
        for (i, j, m, n), w in acc.items():
            for (a1, b1, a2, b2), count in changes.items():
                new[i + a1, j + b1, m + a2, n + b2] += w * count
        acc = new
    return acc


def product(a, b, options):
    mass = pair_mass(a, b, options)
    total = sum(mass.values())
    out = np.zeros(len(CAPS))
    for (i, j, m, n), count in mass.items():
        if j * n:
            out += (
                (count / total)
                * j
                * n
                * np.minimum(1.0, CAPS / i)
                * np.minimum(1.0, CAPS / m)
            )
    return out


def direct(batch, options):
    mass = pair_mass(batch, [], options)
    total = sum(mass.values())
    out = np.zeros(len(CAPS))
    for (i, j, _, _), count in mass.items():
        if j:
            out += (count / total) * j * np.minimum(1.0, CAPS / i)
    return out


def exact(trace, options):
    """Sum step variances and both copies of each nonzero covariance."""
    means = [direct(a, options) for a in trace]
    diag = np.sum(
        [product(a, a, options) - m * m for a, m in zip(trace, means, strict=True)],
        axis=0,
    )
    cov = np.zeros(len(CAPS))
    pairs = 0
    for i, j in combinations(range(len(trace)), 2):
        if set(dict(trace[i])) & set(dict(trace[j])):
            pairs += 1
            cov += 2 * (product(trace[i], trace[j], options) - means[i] * means[j])
    assert np.all(diag + cov >= -1e-8)
    return np.sum(means, axis=0), diag, cov, pairs


def fill(trace, options, previous):
    count = len(previous)
    full = sum(previous.values())
    passed = 0.0
    missing = 0.0
    for targets in trace:
        probs = {k: sum(t > 0 for t in options[k]) / len(options[k]) for k in targets}
        zero = float(np.prod([1 - p for p in probs.values()]))
        passed += 2 * zero * full / count
        missing += 2 * zero
        for k, p in probs.items():
            only = p * float(np.prod([1 - v for j, v in probs.items() if j != k]))
            missing += only
            passed += only * (full - previous[k]) / (count - 1)
    return missing, passed


def simulated(trace, options, index):
    """Use an integer common denominator to count ties exactly."""
    rng = np.random.default_rng(SEED)
    scale = np.zeros((len(CAPS), 9), dtype=np.int32)
    for i in range(1, 9):
        scale[:, i] = (SCALE // i) * np.minimum(CAPS, i)
    look = {k: np.asarray(v, dtype=np.int8) for k, v in options.items()}
    out = []
    for _ in range(N // 5000):
        draws = rng.integers(len(PAIRS), size=(len(index), 5000), dtype=np.int16)
        sim = {key: look[key][draws[index[key[0]]]] for key in look}
        counts = np.zeros((9, 5000), dtype=np.int32)
        col = np.arange(5000)
        for batch in trace:
            if not batch:
                continue
            values = np.asarray([sim[k] for k in batch])
            avail = (values > 0).sum(axis=0)
            passing = (values == 2).sum(axis=0)
            counts[avail, col] += passing
        out.append((scale @ counts).T)
    return np.vstack(out)


def run():
    ref = {
        (r["model"], int(r["added"]), int(r["cap"])): r
        for r in table(DEST / "all-capacities.csv")
    }
    bank = program_groups()
    previous = {k: int(v[0]["public_small"]) for k, v in bank.items()}
    traces = {m: list(batches(m).values()) for m in "ASRT"}
    keys = sorted({k for trace in traces.values() for group in trace for k in group})
    tasks = check_absence(keys)
    index = {k: j for j, k in enumerate(tasks)}
    options = {key: test_options(bank[key]) for key in keys}
    raw = {key: (1 + previous[key],) for key in keys}
    moments = []
    fillers = []
    profiles = [
        dict(id=k, show=j, prior=previous[k, j], tests="".join(map(str, options[k, j])))
        for k, j in keys
    ]
    for m, trace in traces.items():
        expectation, diag, cov, npairs = exact(trace, options)
        baseline = np.sum([direct(g, raw) for g in trace], axis=0)
        sd = np.sqrt(np.maximum(0.0, diag + cov))
        grid = simulated(trace, options, index) - np.rint(SCALE * baseline).astype(int)
        sim = grid / SCALE
        for i, cap in enumerate(CAPS):
            ref2 = ref[m, 2, int(cap)]
            ref0 = ref[m, 0, int(cap)]
            assert isclose(expectation[i], float(ref2["passed"]))
            assert isclose(baseline[i], float(ref0["passed"]))
            delta = expectation[i] - baseline[i]
            y = sim[:, i]
            assert abs(np.mean(y) - delta) < max(1.0e-6, 6 * sd[i] / sqrt(N))
            assert abs(np.std(y) - sd[i]) < max(0.03, 0.03 * sd[i])
            lo, med, hi = np.percentile(y, [2.5, 50, 97.5])
            r = dict(
                model=m,
                cap=int(cap),
                baseline=baseline[i],
                passed=expectation[i],
                net=delta,
                sd=sd[i],
                step_variance=diag[i],
                covariance=cov[i],
                overlap=npairs,
                mc_mean=np.mean(y),
                mc_sd=np.std(y),
                lower=lo,
                median=med,
                upper=hi,
                positive=int((y > 0).sum()),
                zero=int((y == 0).sum()),
                negative=int((y < 0).sum()),
                n=N,
            )
            if cap == 2 or (m == "A" and cap == 8):
                print(
                    m,
                    cap,
                    *(
                        round(r[k], 3)
                        for k in (
                            "net",
                            "sd",
                            "lower",
                            "median",
                            "upper",
                            "positive",
                            "zero",
                            "negative",
                        )
                    ),
                    flush=True,
                )
            moments.append(r)
        for added, version in [(0, raw), (2, options)]:
            gaps, passed = fill(trace, version, previous)
            h = ref[m, added, 2]
            assert isclose(float(h["available"]) + gaps, 200)
            selected = float(h["passed"])
            uniform = 200 * sum(previous.values()) / len(previous)
            fillers.append(
                dict(
                    model=m,
                    added=added,
                    slots=200,
                    matched=200 - gaps,
                    matched_pass=selected,
                    fallback=gaps,
                    fallback_pass=passed,
                    total=selected + passed,
                    uniform=uniform,
                    gap=selected + passed - uniform,
                )
            )
            print(
                " with fill",
                added,
                round(selected + passed, 3),
                round(selected + passed - uniform, 3),
                flush=True,
            )
    outputs = {}
    for stem, rows in [
        ("test-options", profiles),
        ("variation", moments),
        ("filled", fillers),
    ]:
        f = DEST / f"{stem}.csv"
        write_csv(f, rows, freeze=True)
        outputs[f.name] = sha(f)
    save(
        DEST / "variation.json",
        dict(
            protocol=sha(PLAN),
            tasks=len(tasks),
            disjoint=tasks,
            outputs=outputs,
            n=N,
            rng=SEED,
        ),
        freeze=True,
    )


if __name__ == "__main__":
    run()
