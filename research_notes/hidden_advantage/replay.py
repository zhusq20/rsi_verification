"""Exact offline comparisons on frozen hidden-long-02 groups, never rerun programs."""

import csv
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1] / "runs/full_rl/hidden-long-02"
N = 8


def read(arm):
    order = json.loads((ROOT / "order.json").read_text())

    def step(s):
        rows = json.loads((ROOT / arm / "audit" / f"step-{s}.json").read_text())["rows"]
        assert len(rows) == 128
        out = []
        for i, r in enumerate(rows):
            assert r["id"] == order[(s - 1) * 32 + i // 4] and r["slot"] == i % 4
            mask = r.get("mask", "")
            assert r["eight"] == mask.startswith("1" * N)
            assert r["full"] == (mask == "1" * 10)
            # Stop on the first non-pass, including a runtime error or timeout.
            depth = -1 if r["kind"] == "invalid" else len(mask) - len(mask.lstrip("1"))
            out.append((depth, r["consistent"]))
        return out

    with ThreadPoolExecutor(12) as ex:
        groups = np.array(list(ex.map(step, range(1, 801)))).reshape(-1, 4, 2)
    return groups[:, :, 0], groups[:, :, 1].all(axis=1)


def summarize(arm, panel, d):
    # d = -1 for invalid, else number of successes before first failure.
    call = np.minimum(d + 1, N)
    full_cost = call.sum()
    m = (d >= N).sum(1)
    active = (m > 0) & (m < 4)
    # Zero-based first failure depth. Invalid programs force full checking.
    first = np.minimum(np.maximum(0, d.min(1)), N)
    costs = np.array(
        [np.where(first < j, call.sum(1), 4 * j).sum() for j in range(1, N + 1)]
    )
    assert costs[-1] == full_cost
    weights = np.diff(costs, prepend=0)
    target = (d >= N) & active[:, None]
    strict = (d >= N).astype(float)
    norm = (strict.std(axis=1, ddof=1) / (strict.std(axis=1, ddof=1) + 1e-6)) ** 2
    x = first[active]

    def report(method, cost, hit, pos, error=None):
        wrong8 = pos[d < N].sum()
        wrong10 = pos[d < 10].sum()
        return dict(
            arm=arm,
            panel=panel,
            method=method,
            groups=len(d),
            active=active.sum(),
            calls=round(float(cost), 2),
            relative_cost=round(cost / full_cost, 6),
            active_covered=round(float(hit), 2),
            coverage=round(hit / active.sum(), 6),
            positives=round(pos.sum(), 2),
            wrong8=round(wrong8, 2),
            wrong10=round(wrong10, 2),
            wrong10_rate=round(wrong10 / pos.sum(), 6),
            relative_mse="" if error is None else round(error, 6),
        )

    for j in range(1, N + 1):
        y = d >= j
        k = y.sum(1)
        yield report(
            f"prefix_{j}",
            np.minimum(call, j).sum(),
            ((m == k) & active).sum(),
            y & (k < 4)[:, None],
        )
        yield report(
            f"gate_{j}", costs[j - 1], (x < j).sum(), target & (first < j)[:, None]
        )

    # Same expected cost as gate_2. Audit all groups with 1-3 passes on
    # test 1, then take a uniform fraction of the remaining unanimous passes.
    rate = (costs[1] - costs[0]) / (full_cost - costs[0])
    prob = np.where(first == 0, 1.0, rate)
    yield report(
        "one_then_random", costs[1], prob[active].sum(), target * prob[:, None]
    )
    yield report(
        "random_groups",
        costs[1],
        active.sum() * costs[1] / full_cost,
        target * (costs[1] / full_cost),
    )

    def weighted(name, p):
        # Active groups are included with p[first failure], then scaled by its inverse.
        # Number of positive labels before weighting. MSE is for advantage vectors.
        inc = np.r_[p, 0][first]
        err = np.average(1 / p[x] - 1, weights=norm[active])
        return report(name, p @ weights, p[x].sum(), target * inc[:, None], err)

    survival = 1 / np.sqrt(np.arange(1, N + 1))
    yield weighted("sequential", survival)
    budget = survival @ weights
    # Random whole groups, and single random continuation after a fixed prefix.
    for j in range(N):
        initial = weights[:j].sum()
        if initial >= budget:
            break
        rate = (budget - initial) / (full_cost - initial)
        yield weighted(f"flat_{j}", np.r_[np.ones(j), np.full(N - j, rate)])


def main():
    rows = []
    for arm in ["single", "eight"]:
        depth, ok = read(arm)
        assert len(depth) == 25600
        for name, part in [
            ("all", depth),
            ("consistent", depth[ok]),
            ("late", depth[-2560:]),
        ]:
            rows.extend(summarize(arm, name, part))
    with (HERE / "results.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    main()
