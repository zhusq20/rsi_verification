"""Identify exact one-group contrasts in the existing local A/C interventions."""

import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
LOCAL = ROOT.parents[1] / "runs/full_rl/partial-02/local"


def singles(step):
    values = json.loads((LOCAL / f"step-{step}.json").read_bytes())
    rows = [
        json.loads(line)
        for line in (LOCAL / f"batch-{step}.jsonl").read_bytes().splitlines()
    ]
    assert len(rows) == 48
    changes = []
    for j in range(0, 48, 4):
        group = rows[j : j + 4]
        q = group[0]["id"]
        assert all(r["id"] == q for r in group)
        weak = [r["scores"][1] == "P" for r in group]
        strong = [r["scores"] == "PPPP" for r in group]
        corrected = strong if any(strong) else weak
        for arm, reward in [("A", weak), ("C", corrected)]:
            assert (q in values[arm]["kept"]) == (0 < sum(reward) < 4)
        if weak != corrected:
            # Extra tests that by themselves reproduce the C rewards exactly.
            hits = [
                t + 1
                for t in (0, 2, 3)
                if [w and r["scores"][t] == "P" for w, r in zip(weak, group)]
                == corrected
            ]
            changes.append((q, sum(weak), sum(corrected), hits))
    if len(changes) != 1 or not changes[0][3]:
        return
    q, m, k, hits = changes[0]
    for target, before in values["A"]["values"].items():
        after = values["C"]["values"][target]
        # Historical tilt is partial minus full. We use full minus partial.
        yield dict(
            batch=step,
            source=q,
            passes_before=m,
            passes_after=k,
            equivalent_tests=" ".join(map(str, hits)),
            probe=target,
            same=target == q,
            delta=before["tilt_mean"] - after["tilt_mean"],
        )


if __name__ == "__main__":
    rows = [row for step in range(1, 33) for row in singles(step)]
    with (ROOT / "paired.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
