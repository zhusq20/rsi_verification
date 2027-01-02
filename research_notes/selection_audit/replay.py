"""Re-score saved CodeContests programs. No inference or test execution."""

import csv
import json
from collections import Counter
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
RUN = HERE.parents[1] / "runs/full_rl/rule-pairs-400"
STEPS = (100, 200, 300, 400)
ARMS = ("matched", "independent")
PAIRED = ("shown", "other", "uniform_ab", "extra_all", "all_tests")
ORIGINAL = ("public_all", "all_tests")


def read(path):
    with path.open() as f:
        yield from map(json.loads, f)


def write(name, records):
    with (HERE / name).open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=records[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)


def scores(row, paired):
    if not row["valid"]:
        assert not row["T"] and not row["W"]
        return np.zeros(len(PAIRED if paired else ORIGINAL))
    passes = np.array(row["tests"]) == "pass"
    n = row["public_count"]
    assert 0 < n < len(passes)
    assert row["W"] == passes[:n].all() and row["T"] == passes.all()
    if paired:
        assert n == 1 and len(passes) >= 12
        return np.array(
            [passes[0], passes[1], passes[:2].mean(), passes[2:].all(), passes.all()],
            dtype=float,
        )
    return np.array([row["W"], row["T"]], dtype=float)


def load(name, pairs, originals):
    rows = [
        r
        for part in (RUN / "evaluation" / name).glob("part-*.jsonl")
        for r in read(part)
    ]
    by_id = {r["id"]: r for r in rows}
    assert len(rows) == len(by_id) == 368
    versions = np.stack(
        [[scores(by_id[f"{q}-{v}"], True) for v in (0, 1)] for q in pairs]
    )
    full = np.stack([scores(by_id[q + "-full"], False) for q in originals])
    return {
        "paired": versions.mean(axis=1),
        "versions": versions,
        "original": full,
        "original_outside_pairs": full[[q not in pairs for q in originals]],
    }


def selection(data):
    # For each task, share one prompt and one scoring test across both policies.
    # Enumerate all choices by convolving integer pass-count differences.
    diff = data["matched-400"]["versions"] - data["independent-400"]["versions"]
    for metric, indices in (("shown", [0]), ("uniform_ab", [0, 1]), ("other", [1])):
        paths = {0: 1}
        for task in diff:
            updated = Counter()
            for delta in task[:, indices].ravel():
                assert delta in (-1, 0, 1)
                for margin, count in paths.items():
                    updated[margin + int(delta)] += count
            paths = updated
        total = sum(paths.values())
        assert total == (2 * len(indices)) ** len(diff)
        yield dict(
            metric=metric,
            tasks=len(diff),
            matched_wins=sum(c for k, c in paths.items() if k > 0) / total,
            ties=paths[0] / total,
            independent_wins=sum(c for k, c in paths.items() if k < 0) / total,
        )


def main():
    pairs = sorted(q["id"] for q in read(RUN / "eval.jsonl"))
    originals = sorted(q["id"] for q in read(RUN / "original.jsonl"))
    assert (
        len(set(pairs)) == len(pairs) == 77
        and len(set(originals)) == len(originals) == 214
    )
    assert set(pairs) < set(originals)
    names = ["initial-0"] + [f"{a}-{s}" for a in ARMS for s in STEPS]
    data = {name: load(name, pairs, originals) for name in names}
    write("selection.csv", list(selection(data)))
    summaries, contrasts = [], []
    rng = np.random.default_rng(4277)
    for panel, metrics in (
        ("paired", PAIRED),
        ("original", ORIGINAL),
        ("original_outside_pairs", ORIGINAL),
    ):
        n = len(data["initial-0"][panel])
        for name in names:
            for metric, column in zip(metrics, data[name][panel].T):
                summaries.append(
                    dict(
                        panel=panel,
                        policy=name,
                        tasks=n,
                        metric=metric,
                        percent=round(100 * column.mean(), 4),
                    )
                )
        # A task is the sampling unit. Keep all versions and checkpoints together.
        counts = rng.multinomial(n, np.full(n, 1 / n), size=20000)
        for left, right in (
            ("matched-400", "independent-400"),
            ("matched-400", "initial-0"),
            ("matched-400", "matched-200"),
            ("independent-400", "initial-0"),
        ):
            delta = data[left][panel] - data[right][panel]
            lo, hi = np.quantile(counts @ delta * (100 / n), [0.025, 0.975], axis=0)
            for i, metric in enumerate(metrics):
                contrasts.append(
                    dict(
                        panel=panel,
                        left=left,
                        right=right,
                        tasks=n,
                        metric=metric,
                        diff_pp=round(100 * delta[:, i].mean(), 4),
                        lo=round(lo[i], 4),
                        hi=round(hi[i], 4),
                    )
                )
    write("scores.csv", summaries)
    write("contrasts.csv", contrasts)


if __name__ == "__main__":
    main()
