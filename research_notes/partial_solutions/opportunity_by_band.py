"""Post hoc comparisons of reward events and endpoint effects within baseline strata."""

import csv
import json
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
RUN = ROOT / "runs/full_rl/partial-02"
TABLES = ROOT / "experiments/partial_rl/results"


def read_groups(step):
    path = RUN / "A"
    rows = [
        json.loads(line)
        for line in (path / f"batch-{step}.jsonl").read_text().splitlines()
    ]
    audit = json.loads((path / f"audit-{step}.json").read_text())["scores"]
    assert len(rows) == len(audit) == 48
    for i, row in enumerate(rows):
        row["scores"] += audit[i][4:]
    result = []
    for i in range(0, 48, 4):
        group = rows[i : i + 4]
        q = group[0]["id"]
        assert all(r["id"] == q and len(r["scores"]) == 8 for r in group)
        strong = [r["scores"][:4] == "PPPP" for r in group]
        weak = [r["scores"][1] == "P" for r in group]
        assert weak == [r["reward"] for r in group]
        partial = [w and "W" in r["scores"][4:] for r, w in zip(group, weak)]
        pos = sum(p and r["adv"] > 0 for p, r in zip(partial, group))
        mixed = any(strong) and strong != weak
        # An eight-pass answer and a definite partial answer separable by the four tests.
        pair = any(r["scores"] == "PPPPPPPP" for r in group) and any(
            p and not t for p, t in zip(partial, strong)
        )
        result.append(
            (
                q,
                Counter(
                    groups=1,
                    positive=pos,
                    without=pos if not any(strong) else 0,
                    separable=int(pair),
                    separable_tied=int(pair and all(weak)),
                    mixed=int(mixed),
                    tied=int(mixed and all(weak)),
                ),
            )
        )
    return result


def main():
    with (TABLES / "questions.csv").open() as f:
        data = defaultdict(dict)
        for r in csv.DictReader(f):
            data[r["id"]][r["model"]] = r
    events = defaultdict(Counter)
    with ThreadPoolExecutor(8) as pool:
        for batch in pool.map(read_groups, range(1, 384)):
            for q, c in batch:
                events[q].update(c)
    assert set(events) == {q for q in data if data[q]["A"]["split"] == "train"}
    assert all(v["groups"] == 12 for v in events.values())
    total = sum(events.values(), Counter())
    with (TABLES / "training-windows.csv").open() as f:
        ref = next(
            r
            for r in csv.DictReader(f)
            if r["arm"] == "A" and r["end"] == "383" and r["start"] == "1"
        )
    for k, field in zip(
        ["positive", "without", "mixed", "tied"],
        ["positive_partial", "positive_partial_without_T", "with", "tied"],
    ):
        assert total[k] == int(ref[field])
    for split in ("train", "test"):
        for band in ("eligible", "zero", "other", "all"):
            ids = []
            for q, models in data.items():
                r = models["A"]
                label = (
                    "eligible"
                    if r["eligible"] == "True"
                    else "zero"
                    if r["zero"] == "True"
                    else "other"
                )
                if r["split"] == split and band in (label, "all"):
                    ids.append(q)
            print(
                split,
                band,
                len(ids),
                sum((events[q] for q in ids), Counter()) if split == "train" else "",
            )
            if split == "train":
                print(
                    "tasks with a tied pair",
                    sum(events[q]["separable_tied"] > 0 for q in ids),
                )
            # C-B is the gain of strict scoring when a four-pass exists
            # minus the gain of suppressing weak rewards when none exists.
            x = np.array(
                [
                    [float(data[q][a][k]) for a in "ABCD"]
                    for q in ids
                    for k in ("partial", "full")
                ]
            ).reshape(len(ids), 2, 4)
            weights = np.random.default_rng(421).multinomial(
                len(ids), np.full(len(ids), 1 / len(ids)), 5000
            ) / len(ids)
            for a, b in ("BA", "CA", "CB"):
                diff = (x[:, :, ord(a) - 65] - x[:, :, ord(b) - 65]) * 100
                print(
                    a + "-" + b,
                    np.round(
                        np.vstack(
                            [
                                diff.mean(0),
                                np.percentile(weights @ diff, [2.5, 97.5], axis=0),
                            ]
                        ).T,
                        2,
                    ).tolist(),
                )


if __name__ == "__main__":
    main()
