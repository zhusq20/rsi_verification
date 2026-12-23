"""Audit CoVerRL and CURE files locally. No candidate code is executed."""

import hashlib
import json
from collections import Counter
from pathlib import Path

import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
SUFFIX = r" Let's think step by step and output the final answer within \boxed{}."


def question_key(text):
    return "".join(text.split())


def math_split(rows):
    keys = {}
    blank = []
    for row in rows:
        key = question_key(row["prompt"][0]["content"].removesuffix(SUFFIX))
        keys.setdefault(key, []).append(row["id"])
        if not (row["reward_model"]["ground_truth"] or "").strip():
            blank.append(row["id"])
    usable = {key for key, ids in keys.items() if any(i not in blank for i in ids)}
    return {
        "empty_reference_ids": blank,
        "duplicate_question_ids": [ids for ids in keys.values() if len(ids) > 1],
        "unique_with_reference": len(usable),
    }, set(keys)


def code_split(rows):
    counts = Counter()
    reused = repeated = 0
    for row in rows:
        inputs = {}
        for part in ("example", "test"):
            values = row[f"{part}_input"]
            if len(values) != len(row[f"{part}_output"]):
                raise ValueError(f"Unpaired {part} data for {row['task_id']}")
            inputs[part] = {s.replace("\r\n", "\n").rstrip("\n") for s in values}
        repeated += len(inputs["test"]) < len(row["test_input"])
        reused += bool(inputs["example"] & inputs["test"])
        counts[len(inputs["test"] - inputs["example"])] += 1
    return {
        "missing_solutions": sum(r["solutions"] is None for r in rows),
        "test_input_count": dict(
            sorted(Counter(len(r["test_input"]) for r in rows).items())
        ),
        "problems_with_repeated_test_input": repeated,
        "problems_with_test_input_in_examples": reused,
        "unique_nonexample_test_inputs_per_problem": dict(sorted(counts.items())),
    }, {question_key(r["question"]) for r in rows}


def audit(paths, inspect):
    summary, keys = {}, {}
    for split, filename in paths.items():
        path = ROOT / filename
        if path.suffix == ".parquet":
            rows = pq.read_table(
                path, columns=["id", "prompt", "reward_model"]
            ).to_pylist()
        else:
            rows = json.loads(path.read_bytes())
        details, keys[split] = inspect(rows)
        summary[split] = {
            "path": filename,
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "rows": len(rows),
            "distinct_questions": len(keys[split]),
            **details,
        }
    summary["identical_questions_across_splits"] = len(keys["train"] & keys["eval"])
    return summary


if __name__ == "__main__":
    result = {
        "CoVerRL_MATH": audit(
            {
                "train": "runs/tango/datasets/math7500_train.parquet",
                "eval": "runs/tango/datasets/test.parquet",
            },
            math_split,
        ),
        "CURE_CodeContests": audit(
            {
                "train": "data/upstream/cure/CodeContests_train.json",
                "eval": "data/upstream/cure/CodeContests.json",
            },
            code_split,
        ),
    }
    print(json.dumps(result, indent=2))
