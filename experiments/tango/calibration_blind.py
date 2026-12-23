"""Export only problem and proposed answer for blind, replicated judgments."""

import argparse
from collections import Counter
import json
from pathlib import Path
import random

SHARDS = 8
REPEAT_SEED = 271828


def read(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def collect(root):
    questions = read(root / "questions.jsonl")
    design = json.loads((root / "design.json").read_text())
    if design["shards"] != SHARDS or design["size"] != len(questions):
        raise ValueError("Unexpected sampling design")
    outputs = {}
    for path in sorted(root.glob("solver-*-*.jsonl")):
        for row in read(path):
            if row["id"] in outputs or row["status"] not in {"completed", "truncated"}:
                raise ValueError(f"Unexpected output in {path}")
            outputs[row["id"]] = row
    if set(outputs) != {q["id"] for q in questions}:
        raise ValueError("Incomplete question coverage")
    return [
        dict(**q, **{k: v for k, v in outputs[q["id"]].items() if k != "id"})
        for q in questions
    ]


def eligibility(r):
    if r["status"] == "truncated":
        return "truncated"
    return "valid" if r["final"] else "missing"


def entries(rows):
    # Sample before accessing any grades, response lengths or judgments.
    valid = [r for r in rows if eligibility(r) == "valid"]
    rng = random.Random(REPEAT_SEED)
    rng.shuffle(valid)
    shards = [[] for _ in range(SHARDS)]
    for i, row in enumerate(valid):
        content = json.dumps(dict(problem=row["prompt"], proposed_answer=row["final"]))
        offsets = (0, 3, 5) if i < 256 else (0,)
        for trial, offset in enumerate(offsets):
            shard = (i + offset) % SHARDS
            # local_judge.make_messages replaces the system field with VERIFY.
            shards[shard].append(
                dict(
                    id=f"{row['id']}:{trial}",
                    messages=[
                        dict(role="system", content=""),
                        dict(role="user", content=content),
                    ],
                )
            )
    for shard in shards:
        rng.shuffle(shard)
    return shards


def export(root):
    data = collect(root)
    shards = entries(data)
    out = root / "blind"
    out.mkdir()
    for index, shard in enumerate(shards):
        with (out / f"{index}.jsonl").open("x") as f:
            for r in shard:
                print(json.dumps(r), file=f)
    print(Counter(eligibility(x) for x in data))
    print("requests", [len(s) for s in shards])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    export(p.parse_args().root)
