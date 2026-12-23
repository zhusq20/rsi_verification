"""Give each local scorer the boxed reference itself. This only tests acceptance of positives."""

import json
from collections import Counter

from mathruler.grader import extract_boxed_content
from math_verify import parse, verify

from evaluation.datasets_loader import MathDatasetHandler
from examples.reward_function.math import compute_score


def check():
    handler = MathDatasetHandler()
    questions, solutions = handler.load_data()
    labels = [extract_boxed_content(s) for s in solutions]
    assert len(questions) == len(labels) == 500 and all(label not in ("", "None") for label in labels)
    probes = [rf"\boxed{{{label}}}" for label in labels]
    rewards = compute_score(probes, labels)
    tally = Counter()
    for solution, probe, reward in zip(solutions, probes, rewards):
        bare = handler.extract_answer(probe)
        original = bool(handler.compare_answer(probe, solution))
        delimited = bool(verify(parse(solution), parse(f"${bare}$")))
        tally["references"] += 1
        tally["upstream_local_accept"] += original
        tally["mathruler_accuracy_accept"] += int(reward["accuracy"])
        tally["delimited_accept"] += delimited
        tally["delimited_regressions"] += original and not delimited
        tally["delimited_recoveries"] += (not original) and delimited
    return dict(tally)


if __name__ == "__main__":
    print(json.dumps(check(), indent=2))
