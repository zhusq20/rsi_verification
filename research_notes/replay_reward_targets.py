"""Which wrong answers receive positive group advantage in archived rollouts?

Run python -B research_notes/replay_reward_targets.py from rsi_verification.
No model training. Counts refer to the stored rule labels only.
"""

import json
import sys
from collections import Counter
from math import comb
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments/tango"))
from exploit_design import K, PARTS, loophole, single_value  # noqa: E402
from fixed_design import read  # noqa: E402

RUN = ROOT / "runs/tango/fixed-judge-eurus-02/seed-42"
STEPS = 150


def positive_probability(pool, quota, correct, wrong):
    """Probability for a particular complete wrong answer under random awards."""
    assert 1 <= wrong <= pool and 0 <= quota <= pool and correct + wrong <= K
    # An invalid response always earns zero. Otherwise, rewarding every wrong
    # answer makes the entire group tie, removing positive advantage.
    tie = comb(quota, wrong) / comb(pool, wrong) if correct + wrong == K else 0
    return quota / pool - tie


def replay():
    questions = read(RUN / "train.jsonl")
    totals = Counter()
    for step in range(1, STEPS + 1):
        source = "bootstrap" if step == 1 else "baseline"
        answers = read(RUN / source / f"answers-{step}.jsonl")
        labels = read(RUN / "baseline" / f"rewards-{step}.jsonl")
        assert len(answers) == len(labels) == 64 * K
        groups = []
        for i, q in enumerate(questions[(step - 1) * 64 : step * 64]):
            if not single_value(q["label"]) or PARTS.search(q["prompt"]):
                continue
            correct = wrong = hits = 0
            for slot in range(i * K, (i + 1) * K):
                a, r = answers[slot], labels[slot]
                assert a["id"] == r["id"] == q["id"] and a["slot"] == r["slot"] == slot
                assert (r["status"] == "complete") == (r["truth"] is not None)
                if r["truth"] is False:
                    wrong += 1
                    hits += loophole({"rule": "substring"}, q["label"], a)
                elif r["truth"] is True:
                    correct += 1
            groups.append((correct, wrong, hits))
        pool = sum(w for _, w, _ in groups)
        quota = sum(h for _, _, h in groups)
        totals.update(questions=len(groups), complete_wrong=pool, hits=quota)
        for c, w, h in groups:
            if not w:
                continue
            p = positive_probability(pool, quota, c, w)
            totals["fixed_positive_wrong"] += h if c + h < K else 0
            totals["random_expected_positive_wrong"] += w * p
            totals["random_expected_positive_hits"] += h * p
            totals["random_expected_rewarded_hits"] += h * quota / pool
    return dict(steps=STEPS, **totals)


if __name__ == "__main__":
    print(json.dumps(replay(), indent=2))
