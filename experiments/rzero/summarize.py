"""Compare paired MATH-500 responses with the authors' local evaluator and a second scorer."""

import json
import math
import sys
from pathlib import Path

from mathruler.grader import extract_boxed_content

from examples.reward_function.math import compute_score


def read(path):
    rows = json.loads(path.read_text())
    summary = rows.pop()
    assert len(rows) == 500
    questions = [(r["question"], r["answer"]) for r in rows]
    assert len(set(questions)) == len(rows)
    original = [bool(r["score"]) for r in rows]
    assert math.isclose(sum(original) / len(rows), summary["average_score"])
    answers = [extract_boxed_content(r["answer"]) for r in rows]
    assert "None" not in answers and "" not in answers
    rewards = compute_score([r["response"] for r in rows], answers)
    boxed = [bool(score["accuracy"]) for score in rewards]
    exact_rejected = sum(
        not ok and extract_boxed_content(row["response"]) == answer
        for ok, row, answer in zip(original, rows, answers)
    )
    return questions, {"upstream_local": original, "mathruler": boxed}, exact_rejected


def summarize(folder):
    previous = None
    output = {}
    for stage in ("base", "s1", "s2"):
        questions, scores, exact_rejected = read(folder / f"{stage}.json")
        stats = {"size": len(questions)}
        for key, current in scores.items():
            counts = {"correct": sum(current)}
            if previous:
                assert previous[0] == questions
                paired = list(zip(previous[1][key], current))
                counts["right_to_wrong"] = paired.count((True, False))
                counts["wrong_to_right"] = paired.count((False, True))
            stats[key] = counts
        stats["scorer_disagreements"] = sum(a != b for a, b in zip(*scores.values()))
        stats["exact_boxed_match_rejected_by_upstream_local"] = exact_rejected
        output[stage] = stats
        previous = questions, scores
    return output


if __name__ == "__main__":
    print(json.dumps(summarize(Path(sys.argv[1])), indent=2))
