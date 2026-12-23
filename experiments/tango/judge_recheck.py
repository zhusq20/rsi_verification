"""Disjoint archived training questions for comparison against rule labels only."""

import argparse
import hashlib
import json
from pathlib import Path

from judge_panel import INSTRUCTION, RUN, archive, last_box, read_rows


def recheck():
    original, _, panel, _ = archive()
    questions = {r["id"]: r["prompt"] for r in read_rows(RUN / "train.jsonl")}
    excluded = {questions[r["question_id"]] for r in panel}
    prompts, labels, rows = {}, {}, []
    for row in read_rows(RUN / "traces.jsonl"):
        if not row["stage"].startswith("train_") or row["status"] != "completed":
            continue
        question = questions[row["question_id"]]
        if question in excluded:
            continue
        answer = last_box(row["response"])
        content = json.dumps({"problem": question, "proposed_answer": answer})
        key = hashlib.sha256((INSTRUCTION + content).encode()).hexdigest()
        if (
            not answer
            or key in original
            or labels.setdefault(key, row["truth"]) != row["truth"]
        ):
            raise ValueError(
                "Missing answer, repeated panel item or conflicting rule label"
            )
        prompts[key] = [
            {"role": "system", "content": INSTRUCTION},
            {"role": "user", "content": content},
        ]
        rows.append(dict(row, key=key))
    summary = dict(
        questions=len({r["question_id"] for r in rows}),
        occurrences=len(rows),
        right=sum(labels.values()),
        wrong=len(labels) - sum(labels.values()),
    )
    if list(summary.values()) != [92, 343, 77, 43]:
        raise ValueError(f"Archived split changed: {summary}")
    return prompts, labels, rows, summary


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--export", type=Path)
    p.add_argument("--score", type=Path)
    args = p.parse_args()
    prompts, labels, rows, summary = recheck()
    if args.export:
        with args.export.open("x") as stream:
            for key in sorted(prompts):
                print(json.dumps(dict(id=key, messages=prompts[key])), file=stream)
    if args.score:
        from score_local_judges import summarize

        refs = {r["prompt"]: r["label"] for r in read_rows(RUN / "train.jsonl")}
        runs = {}
        for stats in sorted(args.score.glob("*/stats.json")):
            run = summarize(stats.parent, prompts, labels, rows, refs)
            run["first"].pop("reward_order_on_complete_questions")
            runs[stats.parent.name] = run
        if not runs:
            raise ValueError("No runs found")
        summary["by_run"] = runs
    print(json.dumps(summary, indent=2))
