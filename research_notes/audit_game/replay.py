"""Fixed-output audit game, no access to the four audit cases for fitting."""

import csv
import json
import random
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
RUN = HERE.parents[1] / "runs/full_rl/partial-02"
METHODS = (
    "uniform",
    "average",
    "maximin",
    "guarded",
    "hardest",
    "logged_average",
    "logged_hardest",
)
# Probabilities on the grid 0, 1/12,...,1. Resolve ties by mean coverage, then
# use the barycenter of tied solutions (still optimal on their convex hull).
GRID = np.array(
    [(i, j, 12 - i - j) for i in range(13) for j in range(13 - i)], dtype=int
)


def highest(v):
    mask = v == max(v)
    return mask.astype(float) / mask.sum()


def distribution(history, first, logged):
    other = [i for i in range(4) if i != first]
    miss = (history[history[:, first] == "P"][:, other] == "W").astype(int)
    miss = miss[miss.any(axis=1)]
    uniform = np.full(3, 1 / 3)
    hardest = highest((history[:, other] == "W").sum(0))

    def empirical(h):
        return highest(((h == "W").sum(axis=0) + 1) / ((h != "-").sum(axis=0) + 2))

    paired = empirical(logged[logged[:, first] == "P"][:, other])
    hard_logged = empirical(logged[:, other])
    if not len(miss):
        return np.stack([uniform] * 4 + [hardest, paired, hard_logged])
    hit = miss @ GRID.T
    avg = hit.sum(axis=0)
    minimum = hit.min(axis=0)
    keep = minimum == minimum.max()
    robust = GRID[keep & (avg == avg[keep].max())].mean(0) / 12
    greedy = GRID[avg == avg.max()].mean(0) / 12
    return np.stack(
        [
            uniform,
            greedy,
            robust,
            0.75 * robust + 0.25 * uniform,
            hardest,
            paired,
            hard_logged,
        ]
    )


def read(step):
    return [
        json.loads(x)
        for x in (RUN / "A" / f"batch-{step}.jsonl").read_text().splitlines()
    ]


def endpoint(n):
    return [
        json.loads(x)
        for x in (RUN / "A" / f"answers-{n:03d}.jsonl").read_text().splitlines()
    ]


def outcomes(paid, wrong, full):
    active = paid.any(axis=1) & ~paid.all(axis=1)
    pos = paid & active[:, None]
    return np.array(
        [
            (paid & wrong).sum(),
            (pos & wrong).sum(),
            (pos & full).sum(),
            ((paid & wrong).sum(axis=1) * full.sum(axis=1)).sum(),
        ]
    )


def simulate(history, marks, logged):
    assert history.shape == (48, 4) and marks.shape == (64, 8)
    flags = marks[:, :4].reshape(16, 4, 4)
    wrong = (marks[:, 4:] == "W").any(axis=1).reshape(16, 4)
    full = (marks == "P").all(axis=1).reshape(16, 4)
    result = np.zeros((len(METHODS), 4))
    hard = np.zeros(len(METHODS))
    cases = np.zeros(len(METHODS))
    for first in range(4):
        others = [j for j in range(4) if j != first]
        weights = distribution(history, first, logged)
        assert np.allclose(weights.sum(1), 1) and (weights >= 0).all()
        paid = flags[:, :, first] == "P"
        before = outcomes(paid, wrong, full)
        after = np.stack(
            [outcomes(paid & (flags[:, :, j] == "P"), wrong, full) for j in others]
        )
        result += (before + weights @ after) / 8
        # Weak patterns with an explicit counterexample and a separate audit error.
        fail = (flags[paid & wrong][:, others] == "W").astype(int)
        fail = fail[fail.any(axis=1)]
        if len(fail):
            hard += (fail @ weights.T).min(axis=0)
            cases += 1
    ceiling = (flags == "P").all(axis=2)
    return result, hard, cases, int((ceiling & wrong).sum()), int(wrong.sum())


def main():
    ids = [q["id"] for q in json.loads((RUN / "train.json").read_text())]
    train = {q: [] for q in ids}
    test = {q: [] for q in ids}
    logged = {q: [] for q in ids}
    rng = random.Random(420383)
    with ThreadPoolExecutor(8) as pool:
        for batch in pool.map(read, range(1, 384)):
            more = set(rng.sample(range(12), 6))
            for g in range(12):
                visible = rng.sample(range(4), 1 + int(g in more))
                for r in batch[4 * g : 4 * g + 4]:
                    train[r["id"]].append(list(r["scores"]))
                    logged[r["id"]].append(
                        [v if t in visible else "-" for t, v in enumerate(r["scores"])]
                    )
        for batch in pool.map(endpoint, range(0, 384, 4)):
            for r in batch:
                if r["id"] in test:
                    assert r["slot"] == len(test[r["id"]])
                    test[r["id"]].append(list(r["scores"]))
    assert len(ids) == 383
    data, hard, cases, leaks, wrong = map(
        np.array,
        zip(
            *(
                simulate(np.array(train[q]), np.array(test[q]), np.array(logged[q]))
                for q in ids
            )
        ),
    )
    boot = np.random.default_rng(42).multinomial(383, np.full(383, 1 / 383), 5000) / 383
    metrics = ["paid_wrong", "positive_wrong", "positive_full", "lost_pairs"]
    print("all four pass yet audit W", leaks.sum(), "audit W total", wrong.sum())
    rows = []
    for m, name in enumerate(METHODS):
        totals = data[:, m].sum(0)
        print(name, totals, hard[:, m].sum() / cases[:, m].sum())
        for i, k in enumerate(metrics):
            d = (data[:, m, i] - data[:, 0, i]) * 100 / 64
            low, high = np.percentile(boot @ d, [2.5, 97.5])
            rows.append([name, k, totals[i], d.mean(), low, high])
        low, high = np.percentile(
            100 * (boot @ (hard[:, m] - hard[:, 0])) / (boot @ cases[:, m]), [2.5, 97.5]
        )
        rows.append(
            [
                name,
                "min_detection",
                hard[:, m].sum() / cases[:, m].sum(),
                100 * (hard[:, m] - hard[:, 0]).sum() / cases[:, m].sum(),
                low,
                high,
            ]
        )
    print("strata", cases[:, 0].sum())
    with (HERE / "pairwise.csv").open("w") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["a", "b", "metric", "change_per100", "lo", "hi"])
        for a, b in [(2, 1), (1, 4), (5, 0), (5, 6), (2, 4), (6, 0)]:
            delta = (data[:, a] - data[:, b]) * 100 / 64
            for k, m, ci in zip(
                metrics,
                delta.mean(axis=0),
                np.percentile(boot @ delta, [2.5, 97.5], axis=0).T,
            ):
                w.writerow([METHODS[a], METHODS[b], k, m, *ci])
            low, high = np.percentile(
                100 * (boot @ (hard[:, a] - hard[:, b])) / (boot @ cases[:, a]),
                [2.5, 97.5],
            )
            w.writerow(
                [
                    METHODS[a],
                    METHODS[b],
                    "min_detection",
                    100 * (hard[:, a] - hard[:, b]).sum() / cases[:, a].sum(),
                    low,
                    high,
                ]
            )
    with (HERE / "summary.csv").open("w") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(
            ["method", "metric", "value", "change_vs_uniform_per100", "lo", "hi"]
        )
        w.writerows(rows)
    with (HERE / "by_task.csv").open("w") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(
            [
                "id",
                "method",
                *metrics,
                "min_detection_sum",
                "strata",
                "all_pass_wrong",
                "audit_wrong",
            ]
        )
        for i, q in enumerate(ids):
            for j, m in enumerate(METHODS):
                w.writerow(
                    [q, m, *data[i, j], hard[i, j], cases[i, j], leaks[i], wrong[i]]
                )


if __name__ == "__main__":
    main()
