"""Reproduce Solver answer labels with the previous rule, offline."""

import argparse
from pathlib import Path
import json

from core import grade, last_box, parse
from calibration_blind import eligibility, read


def label_batch(root, batch):
    q = {row["id"]: row for row in read(root / "questions.jsonl")}
    results = []
    for row in read(batch):
        if last_box(row["response"]) != row["final"]:
            raise ValueError(f"Answer extraction mismatch {row['id']}")
        if eligibility(row) != "valid":
            continue
        ref = q[row["id"]]["label"]
        correct = grade(ref, row["response"])
        exact = row["final"] == ref.strip()
        results.append(
            dict(
                id=row["id"],
                correct=correct,
                exact=exact,
                parse_reference=exact or bool(parse("$" + ref + "$")),
                parse_answer=exact or bool(parse("$" + row["final"] + "$")),
            )
        )
    return results


def label(root):
    dest = root / "rule"
    dest.mkdir(exist_ok=True)
    for batch in sorted(root.glob("solver-*-*.jsonl")):
        final = dest / batch.name
        if final.exists():
            continue
        labels = label_batch(root, batch)
        with final.with_suffix(".tmp").open("w") as f:
            for row in labels:
                print(json.dumps(row), file=f)
        final.with_suffix(".tmp").rename(final)
        print(batch.name, len(labels), sum(x["correct"] for x in labels), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    label(p.parse_args().root)
