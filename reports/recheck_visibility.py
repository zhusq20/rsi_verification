"""Recheck the P0 contrasts and average over which visible test is graded.

Run from the repository root with python -B reports/recheck_visibility.py.
This reads sealed CSVs only. Both display versions stay together in every draw.
"""

import csv
import hashlib
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "experiments/relapse/results"
ARMS = ("WS", "Skip-S", "SS", "WW")
FIELDS = ("first_error", "second_error", "both_error", "cross_error", "premium")


def read_csv(path, manifest):
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    assert digest == manifest[str(path.relative_to(ROOT))], path
    with path.open(newline="", encoding="utf-8") as src:
        return list(csv.DictReader(src))


def recheck(folder, n, manifest):
    data = {arm: {} for arm in ARMS}
    for row in read_csv(folder / "p0_prompt.csv", manifest):
        if row["arm"] not in data:
            continue
        arm = data[row["arm"]]
        key = (row["cf_id"], int(row["display"]))
        assert key not in arm
        values = [int(row[name]) for name in FIELDS]
        assert values[4] == values[2] - values[3]
        arm[key] = values

    # Match the order in the original report, including its bootstrap seed.
    keys = list(data["WS"])
    assert len(keys) == 2 * n and all(
        d.keys() == data["WS"].keys() for d in data.values()
    )
    for a, b in zip(keys[::2], keys[1::2]):
        assert a[0] == b[0] and (a[1], b[1]) == (0, 1)
    stats = {}
    for arm, values in data.items():
        x = np.array([values[k] for k in keys]).reshape(n, 2, len(FIELDS)).mean(axis=1)
        # Exact expected false reward when grading one uniformly chosen visible test.
        stats[arm] = np.column_stack((x, x[:, :2].mean(axis=1)))
    published = {
        (r["b"], r["metric"]): [float(r[k]) for k in ("estimate", "low", "high")]
        for r in read_csv(folder / "p0_contrasts.csv", manifest)
        if r["group"] == "all" and r["a"] == "WS"
    }
    rng = np.random.default_rng(420102)
    weights = rng.multinomial(n, np.full(n, 1 / n), size=20000) / n
    print(f"\n{n} tasks, percentage points, paired 95% intervals")
    for other in ARMS[1:]:
        delta = stats["WS"] - stats[other]
        lo, hi = np.quantile(weights @ delta, [0.025, 0.975], axis=0)
        results = np.column_stack((delta.mean(axis=0), lo, hi)) * 100
        for name, row in zip((*FIELDS, "uniform_one"), results):
            if name in FIELDS:
                np.testing.assert_allclose(
                    row, published[other, name], atol=0.000006, rtol=0
                )
            print(
                f"WS - {other:6} {name:14} {row[0]:+.2f} [{row[1]:+.2f}, {row[2]:+.2f}]"
            )
        counts = [(delta[:, 4] * s > 0).sum() for s in (1, -1)]
        print(f"Premium higher/tied/lower: {counts[0]}/{n - sum(counts)}/{counts[1]}")


if __name__ == "__main__":
    checks = json.loads((BASE / "checks.json").read_text(encoding="utf-8"))
    recheck(BASE, 293, checks)
    recheck(BASE / "supplement", 251, checks)
