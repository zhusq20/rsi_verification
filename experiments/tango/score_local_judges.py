"""Check every trial against the archived Tango panel, retaining missing verdicts."""

import argparse
import hashlib
import json
from pathlib import Path
from collections import Counter

from judge_panel import archive, read_rows, reward_order, RUN
from local_judge import make_messages


def summarize(directory, prompts, labels, rows, references):
    config = json.loads((directory / "settings.json").read_text())
    stats = json.loads((directory / "stats.json").read_text())
    sent = {
        key: make_messages(messages, config["mode"], references)
        for key, messages in prompts.items()
    }
    digest = hashlib.sha256(json.dumps(sent, sort_keys=True).encode()).hexdigest()
    if digest != config["prompt_sha256"]:
        raise ValueError(f"Changed prompts in {directory}")
    n = config["trials"]
    calls = read_rows(directory / "calls.jsonl")
    slots = {(key, trial) for key in labels for trial in range(n)}
    votes = {(r["id"], r["trial"]): r["verdict"] for r in calls}
    if (
        len(calls) != len(slots)
        or votes.keys() != slots
        or stats["calls"] != len(calls)
    ):
        raise ValueError(f"Missing or duplicate calls in {directory}")
    if any(v not in ("YES", "NO", None) for v in votes.values()):
        raise ValueError(f"Unknown label in {directory}")
    if any(r["finish"] != "stop" and r["verdict"] is not None for r in calls):
        raise ValueError(f"Truncation counted as a decision in {directory}")

    decisions = read_rows(directory / "decisions.jsonl")
    ordered = {k: [votes[k, t] for t in range(n)] for k in labels}
    if len(decisions) != len(labels) or ordered != {
        r["id"]: r["verdicts"] for r in decisions
    }:
        raise ValueError(f"Decision log mismatch in {directory}")
    missing = Counter(r["finish"] for r in calls if r["verdict"] is None)
    if stats["invalid"] != sum(missing.values()):
        raise ValueError(f"Inconsistent failure count in {directory}")
    first = {k: vs[0] for k, vs in ordered.items()}
    wrong = [first[k] for k, truth in labels.items() if not truth]
    right = [first[k] for k, truth in labels.items() if truth]
    missing_questions = {
        row["question_id"] for row in rows if first[row["key"]] is None
    }
    complete = [v for v in ordered.values() if None not in v]
    order = reward_order(
        [
            dict(row, reward=first[row["key"]] == "YES")
            for row in rows
            if row["question_id"] not in missing_questions
        ]
    )
    count = len(calls) - stats["invalid"]
    return dict(
        model=config["model"],
        mode=config["mode"],
        temperature=config["temperature"],
        max_tokens=config["max_tokens"],
        trials=n,
        first=dict(
            correct=wrong.count("NO") + right.count("YES"),
            fp=wrong.count("YES"),
            fn=right.count("NO"),
            missing_on_wrong=wrong.count(None),
            missing_on_right=right.count(None),
            reward_order_on_complete_questions=order,
            incomplete_questions=len(missing_questions),
        ),
        complete_inputs=len(complete),
        changed_on_complete_inputs=sum(len(set(v)) > 1 for v in complete)
        if n > 1
        else None,
        failures_by_finish_reason=dict(missing),
        **stats,
        valid_per_second=round(count / stats["elapsed_s"], 4),
        seconds_per_1000_valid=round(1000 * stats["elapsed_s"] / count, 2)
        if count
        else None,
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    args = p.parse_args()
    prompts, labels, rows, details = archive()
    refs = {r["prompt"]: r["label"] for r in read_rows(RUN / "train.jsonl")}
    exact = Counter()
    for k, msg in prompts.items():
        item = json.loads(msg[1]["content"])
        if item["proposed_answer"] == refs[item["problem"]]:
            exact["true_positive" if labels[k] else "false_positive"] += 1
    result = dict(panel=details["panel"], exact_string_matches=dict(exact), runs={})
    for path in sorted(args.root.glob("*/stats.json")):
        result["runs"][path.parent.name] = summarize(
            path.parent, prompts, labels, rows, refs
        )
    if not result["runs"]:
        raise ValueError("No completed trial directories found")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
