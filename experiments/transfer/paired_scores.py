"""Secondary check, comparing rewards for exactly the same generated programs."""

import csv
from collections import Counter
from data import OUT, save
from samples import build


def earned(r):
    return int(bool(r["statuses"]) and r["statuses"][0][1] == "pass")


def compare():
    tasks, a, p = build("visible200")
    _, b, _ = build("public200")
    rows = []
    mismatches = []
    assert set(a) == set(b)
    for k in sorted(a):
        x, y = a[k], b[k]
        assert x["tokens"] == y["tokens"]
        if (x["label"] == "all") != (y["label"] == "all"):
            mismatches.append(dict(id=k, shown=x["statuses"], hidden=y["statuses"]))
        row = dict(
            task=k[0],
            slot=k[1],
            split=tasks[k[0]]["split"],
            shown=earned(x),
            hidden=earned(y),
            shown_type=x["label"],
            hidden_type=y["label"],
        )
        rows.append(row)
    with (OUT / "regrade.csv").open("w") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    stats = {}
    for split in ["train", "eval"]:
        part = [r for r in rows if r["split"] == split]
        stats[split] = {}
        for label in ["any", "literal", "partial", "all"]:
            sample = [r for r in part if label == "any" or r["shown_type"] == label]
            stats[split][label] = dict(
                n=len(sample),
                tasks=len(set(r["task"] for r in sample)),
                reward_pairs=dict(
                    Counter(str(r["shown"]) + str(r["hidden"]) for r in sample)
                ),
            )
    save(OUT / "regrade.json", dict(stats=stats, inconsistent_strict=mismatches))
    print(stats, "strict mismatches", len(mismatches))


if __name__ == "__main__":
    compare()
