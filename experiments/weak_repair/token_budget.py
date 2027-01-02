"""Post hoc comparison at fixed generation budgets, using exact random order over 8 draws."""

import math
import numpy as np
from report import OUT, ARMS, tasks, lines, check, N, write

LIMITS = (2048, 4096, 8192, 16384)


def likelihood(lengths, ok, limits=LIMITS):
    # Prefix before first success consists only of failures. Each prefix set of k failures
    # in any order, followed by a particular success, has probability 1/(n*C(n-1,k)).
    n = len(ok)
    assert n == len(lengths)
    good = [length for length, v in zip(lengths, ok) if v]
    if not good:
        return np.zeros(len(limits))
    states = [(0, 0)]
    for length, v in zip(lengths, ok):
        if not v:
            states += [(k + 1, total + length) for k, total in states]
    result = np.zeros(len(limits))
    for k, total in states:
        w = 1 / (n * math.comb(n - 1, k))
        for length in good:
            for j, b in enumerate(limits):
                if total + length <= b:
                    result[j] += w
    return result


def main():
    data = {}
    means = []
    deltas = []
    for a in "S" + ARMS:
        obs = []
        for n, qs, seed in tasks():
            if n >= 918:
                break
            rows = lines(OUT / a / f"eval-{n:04d}.jsonl")
            check(rows, qs, seed)
            for j in range(min(918 - n, len(qs))):
                batch = rows[j * N : j * N + N]
                ok = [r["scores"] == "PPPPPPPP" for r in batch]
                lengths = [r["length"] for r in batch]
                vals = likelihood(lengths, ok)
                assert np.isclose(vals[-1], any(ok)) and all(np.diff(vals) >= 0)
                obs.append(vals)
        data[a] = np.array(obs)
        assert len(obs) == 918
        means.append(dict(arm=a, **dict(zip(map(str, LIMITS), data[a].mean(axis=0)))))
    w = np.random.default_rng(421).multinomial(918, np.full(918, 1 / 918), 10000) / 918
    for a, b in ("PR", "PS", "TR", "TS", "PU", "PT", "UR", "US", "RS"):
        diff = (data[a] - data[b]) * 100
        for budget, est, (lo, hi) in zip(
            LIMITS, diff.mean(axis=0), np.percentile(w @ diff, [2.5, 97.5], axis=0).T
        ):
            deltas.append(
                dict(contrast=a + "-" + b, budget=budget, estimate=est, lo=lo, hi=hi)
            )
    write("budget-means.csv", means)
    write("budget-contrasts.csv", deltas)


if __name__ == "__main__":
    main()
