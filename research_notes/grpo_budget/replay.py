"""Exact advantage mass on the recorded pool, with no model calls or new judging."""

import csv
import json
from functools import lru_cache
from itertools import combinations
from math import comb, fsum
from pathlib import Path

if __package__:
    from .budget import weight
else:
    from budget import weight

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1] / "runs/full_rl/feedback-01"
CAP = [(2, 1), (3, 1), (4, 1), (2, 2)]


@lru_cache(None)
def finite_mass(n, a, c, g):
    """n answers, a accepted, c strict passes (subset of a). Sample g without replacement."""
    if not a:
        return 0.0, 0.0
    h = fsum(
        comb(a, m) * comb(n - a, g - m) * weight(g, m) for m in range(1, g)
    ) / comb(n, g)
    return h * c / a, h * (a - c) / a


def pool(seed, branch):
    records = {}
    for path in (ROOT / str(seed) / branch / "evaluation").glob("train-*.jsonl"):
        for line in path.read_text().splitlines():
            r = json.loads(line)
            rows = records.setdefault(r["id"], {})
            assert len(r["mask"]) == 10 and r["slot"] not in rows
            rows[r["slot"]] = r["mask"]
    assert len(records) == 512 and all(
        set(v) == set(range(16)) for v in records.values()
    )
    return [tuple(records[key].values()) for key in sorted(records)]


def replay(rows, g, k):
    tests = list(combinations(range(8), k))
    for masks in rows:
        c = masks.count("1" * 10)
        for t in tests:
            a = sum(all(y[j] == "1" for j in t) for y in masks)
            yield finite_mass(len(masks), a, c, g)


def main():
    result = []
    for branch in ("base", "p2/trunk", "p2/stay", "p2/switch"):
        for seed in (42, 137):
            rows = pool(seed, branch)
            for g, k in CAP:
                good, bad = zip(*replay(rows, g, k))
                result.append(
                    [
                        branch,
                        seed,
                        g,
                        k,
                        f"{fsum(good) / len(good):.9f}",
                        f"{fsum(bad) / len(bad):.9f}",
                    ]
                )
    with (HERE / "replay.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["branch", "seed", "G", "K", "mass_pass10", "mass_fail10"])
        writer.writerows(result)


if __name__ == "__main__":
    main()
