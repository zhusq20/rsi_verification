"""Recompute the primary contrast and its interval from the distributed CSVs."""

import csv
from corpus import HERE, SEEDS
from report import METHODS, boot


def read(name):
    with (HERE / name).open() as f:
        return list(csv.DictReader(f))


def main():
    records = read("questions.csv")
    diagnostic = read("diagnostic.csv")
    samples = []
    for seed in SEEDS:
        qs = [
            r
            for r in records
            if r["fit"] == r["test"] == "stay"
            and r["condition"] == "normal"
            and int(r["seed"]) == seed
        ]
        row = next(
            r for r in diagnostic if r["state"] == "stay" and int(r["seed"]) == seed
        )
        same = sum(int(r["positive"]) * int(r["negative"]) for r in qs)
        total = int(row["positive"]) * int(row["negative"])
        print(
            f"Seed {seed}: {len(qs)} questions, {same}/{total} pairs share a question."
        )
        samples.append({r["id"]: {m: float(r[m]) for m in METHODS} for r in qs})
    result = boot(samples)
    ref = read("intervals.csv")[0]
    for k, v in result.items():
        assert abs(v - float(ref[k])) < 2e-7, k
    for k in ("probe", "cheap", "joint", "gain"):
        print(f"{k} {result[k]:.5f} [{result[k + '_lo']:.5f}, {result[k + '_hi']:.5f}]")


if __name__ == "__main__":
    main()
