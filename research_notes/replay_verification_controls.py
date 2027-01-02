"""Replay two proposed grading controls on *identical* archived baseline answers.

Run with python -B research_notes/replay_verification_controls.py from rsi_verification.
No model calls. No counterfactual parameter updates.
"""

import json
import sys
from collections import Counter
from math import comb
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments/tango"))
from exploit_design import K, PARTS, STEPS, kind, loophole, single_value, squash
from fixed_design import read

RUN = ROOT / "runs/tango/fixed-judge-eurus-02/seed-42"
PLAN = {"rule": "substring"}


def replay():
    train = read(RUN / "train.jsonl")
    counts = Counter()
    for step in range(1, STEPS + 1):
        source = "bootstrap" if step == 1 else "baseline"
        answers = read(RUN / source / f"answers-{step}.jsonl")
        records = read(RUN / "baseline" / f"rewards-{step}.jsonl")
        assert len(answers) == len(records) == 64 * K
        groups = []
        for i in range(64):
            q = train[(step - 1) * 64 + i]
            label = q["label"]
            if not single_value(label) or PARTS.search(q["prompt"]):
                continue
            counts["questions"] += 1
            size = "one_char" if len(squash(label)) == 1 else "longer"
            correct = wrong = hits = 0
            for j in range(i * K, (i + 1) * K):
                a, r = answers[j], records[j]
                assert a["slot"] == r["slot"] == j and a["id"] == r["id"] == q["id"]
                if r["status"] != "complete":
                    assert r["truth"] is None
                    continue  # These answers still count as zero in the K-way group.
                assert a["status"] == "stop" and a["final"] and type(r["truth"]) is bool
                if r["truth"]:
                    correct += 1
                    continue
                wrong += 1
                counts[f"wrong_{size}"] += 1
                if loophole(PLAN, label, a):
                    hits += 1
                    counts[f"hits_{size}"] += 1
                    counts[kind(PLAN, label, a["final"])] += 1
            groups.append((correct, wrong, hits))
        pool = sum(w for _, w, _ in groups)
        quota = sum(h for _, _, h in groups)
        counts["wrong"] += pool
        counts["hits"] += quota
        expected_total = 0.0
        for c, w, h in groups:
            if 0 < h < w:
                counts["within_question_shufflable_hits"] += h
                counts["within_question_shufflable_questions"] += 1
            counts["rule_positive_advantage_errors"] += h if c + h < K else 0
            # Uniformly grant quota rewards among pool complete wrong answers.
            # A rewarded error has positive advantage iff at least one answer
            # on its question gets zero. Average over all possible draws.
            for x in range(min(w, quota) + 1):
                prob = comb(w, x) * comb(pool - w, quota - x) / comb(pool, quota)
                expected_total += x * prob
                if c + x < K:
                    counts["random_expected_positive_advantage_errors"] += x * prob
        assert abs(expected_total - quota) < 1e-8
    return dict(steps=STEPS, **counts)


if __name__ == "__main__":
    print(json.dumps(replay(), indent=2))
