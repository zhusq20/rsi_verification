"""Check the proposed RL budget from the rsi_verification root. No training.

Run python -B research_notes/check_rl_plan_pools.py. No candidate code is executed.
The numeric label filter gives candidates, not audited single-answer questions.
"""

import json
import sys
from pathlib import Path

import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments/tango"))
from calibration_blind import collect  # noqa: E402
from check_published_splits import SUFFIX  # noqa: E402
from exploit_design import BATCH, PARTS, single_value, training  # noqa: E402
from fixed_design import BASE, CAL, read  # noqa: E402
from fixed_eurus import norm  # noqa: E402

TANGO = Path("runs/tango")


def math_rows(name):
    rows = pq.read_table(
        TANGO / f"datasets/{name}.parquet", columns=["prompt", "reward_model"]
    )
    return [
        dict(
            prompt=row["prompt"][0]["content"].removesuffix(SUFFIX).strip(),
            label=row["reward_model"]["ground_truth"],
        )
        for row in rows.to_pylist()
    ]


def evaluate_math_budget():
    math = math_rows("math7500_train")
    test = math_rows("test")
    calibration = collect(CAL)
    exclusions = math + test + read(BASE / "train.jsonl") + calibration
    train, stats = training(exclusions, seed=1, size=300 * BATCH)
    # Freeze the list of archived splits so future runs cannot change this check.
    archived = [
        TANGO / name / "train.jsonl"
        for name in (
            ".",
            "baseline-01",
            "baseline-02",
            "baseline-03",
            "fixed-judge-01",
            "native-preflight",
            "paper-baseline-01",
            "paper-baseline-02",
            "paper-smoke-01",
            "paper-smoke-02",
            "fixed-judge-eurus-02/seed-42",
        )
    ]
    blocked = {norm(r["prompt"]) for r in test + calibration}
    for path in archived:
        blocked.update(norm(r["prompt"]) for r in read(path))
    candidates = {
        norm(r["prompt"])
        for r in math
        if r["label"] and single_value(r["label"]) and not PARTS.search(r["prompt"])
    } - blocked
    selected = {norm(r["prompt"]) for r in train}
    return dict(
        eurus_eligible=stats["eligible"],
        eurus_selected_distinct_seed_1=len(selected),
        math_eval_candidates_before_review=len(candidates),
        identical_questions_after_whitespace_removal=len(selected & candidates),
    )


def code_pool(name):
    rows = json.loads(Path(f"data/upstream/cure/{name}.json").read_bytes())
    counts = {}
    for row in rows:
        inputs = {}
        for source in ("example", "test"):
            data, outputs = row[source + "_input"], row[source + "_output"]
            if (
                not data
                or len(data) != len(outputs)
                or not all(s.strip() for s in data + outputs)
            ):
                break
            inputs[source] = {s.replace("\r\n", "\n").rstrip("\n") for s in data}
        else:
            counts[norm(row["question"])] = len(inputs["test"] - inputs["example"])
    return counts


def evaluate_code_budget():
    train, test = code_pool("CodeContests_train"), code_pool("CodeContests")
    return dict(
        distinct_train_with_ten_nonexample_inputs=sum(
            n == 10 and key not in test for key, n in train.items()
        ),
        distinct_eval_with_nonexample_inputs=sum(n > 0 for n in test.values()),
        eval_with_ten_nonexample_inputs=sum(n == 10 for n in test.values()),
    )


if __name__ == "__main__":
    if Path.cwd() != ROOT:
        raise SystemExit(f"Run from {ROOT}")
    print(
        json.dumps(
            dict(math=evaluate_math_budget(), code=evaluate_code_budget()), indent=2
        )
    )
