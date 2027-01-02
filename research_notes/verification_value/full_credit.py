"""Decompose all-pass groups on the three frozen Codeforces single-test runs."""

import csv
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from collect import SOURCES, RUNS, batch

HERE = Path(__file__).resolve().parent


def count(seed, batches):
    stats = Counter()
    for groups in batches:
        for first, _, tests, audit in groups:
            stats["groups"] += 1
            four = first & tests[0] & tests[1] & tests[2]
            eight = four & audit[0] & audit[1] & audit[2] & audit[3]
            if first != 15:
                stats["F"] += int(0 < four < first)
                continue
            stats["all_pass"] += 1
            stats["none_four"] += int(four == 0)
            stats["all_four"] += int(four == 15)
            stats["E"] += int(0 < four < 15)
            stats["E_with_eight"] += int(0 < four < 15 and eight != 0)
    path = RUNS / ("tied-01" if seed == 42 else SOURCES[seed])
    with (path / "training-windows.csv").open() as f:
        ref = next(
            r
            for r in csv.DictReader(f)
            if r["arm"] == "A" and r["start"] == "1" and r["end"] == "383"
        )
    assert stats["groups"] == int(ref["groups"]) == 4596
    assert stats["E"] == int(ref["tied"])
    assert stats["E"] + stats["F"] == int(ref["with"])
    assert stats["all_pass"] == stats["none_four"] + stats["E"] + stats["all_four"]
    return dict(seed=seed, **stats)


if __name__ == "__main__":
    with ThreadPoolExecutor(8) as pool:
        results = [
            count(seed, pool.map(batch, [(seed, s) for s in range(1, 384)]))
            for seed in SOURCES
        ]
    with (HERE / "full_credit.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=results[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(results)
