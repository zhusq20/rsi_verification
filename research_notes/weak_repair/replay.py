"""Fixed-output simulation. Policies can only query the first four binary tests."""

import csv
import json
import random
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
RUN = HERE.parents[1] / "runs/full_rl/partial-02"
METHODS = (
    "single",
    "rotate",
    "two",
    "recycle",
    "ties",
    "active",
    "four",
    "half_two",
    "half_recycle",
    "half_ties",
    "half_active",
)
METRICS = (
    "paid_wrong",
    "positive_wrong",
    "positive_full",
    "lost",
    "active_groups",
    "calls",
    "adv_wrong",
    "adv_full",
    "adv_total",
)


def read_step(pair):
    arm, step = pair
    folder = RUN / arm
    records = [
        json.loads(line)
        for line in (folder / f"batch-{step}.jsonl").read_text().splitlines()
    ]
    audit = json.loads((folder / f"audit-{step}.json").read_text())["scores"]
    assert len(records) == len(audit) == 48
    ids = [r["id"] for r in records[::4]]
    assert len(set(ids)) == 12 and [i for i in ids for _ in range(4)] == [
        r["id"] for r in records
    ]
    marks = np.array(
        [list(r["scores"] + s[4:]) for r, s in zip(records, audit)]
    ).reshape(12, 4, 8)
    return ids, marks


def choose(method, order, rank, ask):
    # One invisible test per group at a time, shared by all surviving answers.
    winners = [list(range(4)) for _ in order]
    depth = [0] * len(order)
    half = method.startswith("half_")
    method = method.removeprefix("half_")
    budget = (6 if half else 8) * len(order)
    used = 0

    def check(i, test):
        nonlocal used
        used += len(winners[i])
        winners[i] = [j for j in winners[i] if ask(i, j, test)]
        depth[i] += 1

    for i, tests in enumerate(order):
        check(i, 1 if method == "single" else tests[0])
        if method == "two" and (not half or rank[i] < len(order) // 2):
            # Uniform baseline executes both even if the first fails.
            second = [ask(i, j, tests[1]) for j in range(4)]
            used += 4
            winners[i] = [j for j in winners[i] if second[j]]
        if method == "four":
            for t in tests[1:]:
                check(i, t)
    if method in ("recycle", "ties", "active"):
        for d in (1, 2, 3):

            def priority(i):
                tie = len(winners[i]) == 4
                if method == "ties":
                    return (not tie, rank[i])
                if method == "active":
                    return (tie, rank[i])
                return (False, rank[i])

            for i in sorted(range(len(order)), key=priority):
                if depth[i] == d and 0 < len(winners[i]) <= budget - used:
                    check(i, order[i][d])
    assert method == "four" or used <= budget
    return np.array([[j in kept for j in range(4)] for kept in winners]), used


def score(ids, marks, step):
    rng = random.Random(42000 + step)
    order = [rng.sample(range(4), 4) for _ in ids]
    rank = rng.sample(range(len(ids)), len(ids))
    decisions = {}
    for method in METHODS:
        queries = set()

        def ask(i, j, t):
            assert 0 <= t < 4 and (i, j, t) not in queries
            queries.add((i, j, t))
            return marks[i, j, t] == "P"

        paid, used = choose(method, order, rank, ask)
        assert used == len(queries)
        decisions[method] = (
            paid,
            np.bincount([i for i, _, _ in queries], minlength=len(ids)),
        )
    # Offline diagnostics only. No audit mark is used above.
    wrong = (marks[:, :, 4:] == "W").any(axis=2)
    full = (marks == "P").all(axis=2)
    possible = (wrong & decisions["rotate"][0]).sum(axis=1) * full.sum(axis=1)
    assert np.array_equal(decisions["four"][0], (marks[:, :, :4] == "P").all(axis=2))
    for method in ("recycle", "ties", "active"):
        assert np.all(decisions[method][0] <= decisions["two"][0])
        assert np.all(decisions["four"][0] <= decisions[method][0])
    for method in ("half_recycle", "half_ties", "half_active"):
        assert np.all(decisions[method][0] <= decisions["rotate"][0])
        assert np.all(decisions["four"][0] <= decisions[method][0])
    result = {}
    for method, (paid, calls) in decisions.items():
        active = (paid.sum(axis=1) > 0) & (paid.sum(axis=1) < 4)
        positive = paid & active[:, None]
        lost = (paid & wrong & decisions["rotate"][0]).sum(axis=1) * full.sum(axis=1)
        adv = np.maximum(
            0.0,
            (paid - paid.mean(axis=1, keepdims=True))
            / (paid.std(axis=1, ddof=1, keepdims=True) + 1e-6),
        )
        assert np.array_equal(positive, adv > 0)
        result[method] = np.stack(
            [
                (paid & wrong).sum(axis=1),
                (positive & wrong).sum(axis=1),
                (positive & full).sum(axis=1),
                lost,
                active,
                calls,
                (adv * wrong).sum(axis=1),
                (adv * full).sum(axis=1),
                adv.sum(axis=1),
            ],
            axis=1,
        )
    return possible, result


def save(name, rows):
    with (HERE / name).open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def main():
    summaries = []
    per_task = []
    estimates = []
    for arm in "ABCD":
        cnt = Counter()
        n_pairs = Counter()
        stats = defaultdict(lambda: np.zeros((len(METHODS), len(METRICS)), dtype=float))
        with ThreadPoolExecutor(10) as pool:
            for step, (ids, marks) in enumerate(
                pool.map(read_step, [(arm, j) for j in range(1, 384)]), 1
            ):
                cnt.update(ids)
                possible, results = score(ids, marks, step)
                for i, q in enumerate(ids):
                    n_pairs[q] += int(possible[i])
                    stats[q] += np.array([results[m][i] for m in METHODS])
        assert len(cnt) == 383 and set(cnt.values()) == {12}
        arr = np.stack(list(stats.values()))
        for q, x in stats.items():
            for m, vals in zip(METHODS, x):
                per_task.append(
                    dict(
                        arm=arm,
                        id=q,
                        policy=m,
                        possible=n_pairs[q],
                        **dict(
                            zip(
                                METRICS,
                                [
                                    int(v) if j < 6 else round(v, 5)
                                    for j, v in enumerate(vals)
                                ],
                            )
                        ),
                    )
                )
        for m, vals in zip(METHODS, arr.sum(axis=0)):
            summaries.append(
                dict(
                    arm=arm,
                    policy=m,
                    programs=sum(cnt.values()) * 4,
                    possible=sum(n_pairs.values()),
                    **dict(
                        zip(
                            METRICS,
                            [
                                int(v) if j < 6 else round(v, 5)
                                for j, v in enumerate(vals)
                            ],
                        )
                    ),
                )
            )
        if arm == "A":
            assert (
                summaries[0]["positive_wrong"] == 2839
                and summaries[0]["positive_full"] == 617
            )
        for a, b in (
            ("recycle", "two"),
            ("active", "recycle"),
            ("ties", "recycle"),
            ("active", "ties"),
            ("half_recycle", "half_two"),
            ("half_active", "half_recycle"),
            ("half_ties", "half_recycle"),
            ("half_active", "half_ties"),
        ):
            diff = arr[:, METHODS.index(a), :3] - arr[:, METHODS.index(b), :3]
            diff = diff / 48 * 100
            weights = (
                np.random.default_rng(421).multinomial(383, np.full(383, 1 / 383), 5000)
                / 383
            )
            for k, v, ci in zip(
                METRICS,
                diff.mean(0),
                np.percentile(weights @ diff, [2.5, 97.5], axis=0).T,
            ):
                estimates.append(
                    dict(
                        arm=arm,
                        contrast=a + "-" + b,
                        metric=k,
                        pp=round(v, 4),
                        lo=round(ci[0], 4),
                        hi=round(ci[1], 4),
                    )
                )
    save("summary.csv", summaries)
    save("questions.csv", per_task)
    save("contrasts.csv", estimates)


if __name__ == "__main__":
    main()
