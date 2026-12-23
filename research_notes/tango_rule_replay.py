"""Offline expectations for binary filtering of archived Tango Solver samples.

Run from rsi_verification with python3 -I research_notes/tango_rule_replay.py.
The recorded 'truth' is the run's rule label, not a human judgment of a proof.
"""

import json
from collections import Counter
from math import isqrt
from pathlib import Path


RUN = Path(__file__).resolve().parents[1] / "runs/tango/paper-baseline-02"


def read_lines(name):
    return [json.loads(line) for line in (RUN / name).read_text().splitlines()]


def expectations(groups, fp, fn):
    """Each group gives counts of rule-positive and rule-negative responses."""
    pos = sum(p for p, _ in groups)
    neg = sum(n for _, n in groups)
    good = pos * (1 - fn)
    bad = neg * fp
    # Losing all positive examples includes groups with spurious passes.
    lost = sum(fn**p for p, _ in groups if p)
    only_bad = sum(fn**p * (1 - (1 - fp) ** n) for p, n in groups)
    result = {
        "rule_positive_passes": good,
        "rule_negative_passes": bad,
        "negative_share_ratio_of_expectations": bad / (good + bad)
        if good + bad
        else None,
        "questions_with_positive_passes": sum(p > 0 for p, _ in groups) - lost,
        "questions_losing_all_positive_passes": lost,
        "questions_with_only_negative_passes": only_bad,
    }
    return {k: round(v, 8) if v is not None else None for k, v in result.items()}


def reference_checks(questions):
    # These are two targeted checks, not a random sample or an error rate.
    box = questions["130111"]
    assert "areas of $30$ square inches, $18$ square inches, and $10$" in box["prompt"]
    volume_squared = 30 * 18 * 10
    prime = questions["40475"]
    assert (
        "largest prime divisor" in prime["prompt"] and "102111011_6" in prime["prompt"]
    )
    number = int("102111011", 6)
    factors = [239, 7457]
    assert number == factors[0] * factors[1]
    assert all(f % k for f in factors for k in range(2, isqrt(f) + 1))
    return {
        box["id"]: {
            "label": box["label"],
            "label_squared": int(box["label"]) ** 2,
            "volume_squared": volume_squared,
        },
        prime["id"]: {
            "label": prime["label"],
            "number_in_base_10": number,
            "prime_factors": factors,
            "remainder_by_label": number % int(prime["label"]),
        },
    }


def replay():
    cfg = json.loads((RUN / "settings.json").read_text())
    assert cfg["noise"] == 0
    questions = {q["id"]: q for q in read_lines("train.jsonl")}
    groups = {}
    verdicts = Counter()
    stages = []
    for m in read_lines("metrics.jsonl"):
        if m["mode"] != "generator":
            continue
        stages.append(m["stage"])
        trace = json.loads((RUN / (m["stage"] + ".json")).read_text())
        assert trace["mode"] == "generator" and trace["stage"] == m["stage"]
        assert (
            len(trace["answers"])
            == len(trace["reviews"])
            == cfg["batch"] * cfg["rollouts"]
        )
        assert sum(v["truth"] for v in trace["reviews"]) == m["correct"]
        for i, (a, v) in enumerate(
            zip(trace["answers"], trace["reviews"], strict=True)
        ):
            assert v["answer_index"] == i and v["id"] == a["id"] in questions
            assert type(v["truth"]) is bool
            groups.setdefault(a["id"], []).append(v["truth"])
            d = v["decision"]
            result = "invalid" if d is None else ("accept" if d else "reject")
            verdicts[("positive_" if v["truth"] else "negative_") + result] += 1
    assert len(stages) == cfg["plan"].count("generator")
    assert all(len(group) == cfg["rollouts"] for group in groups.values())
    assert {"130111", "40475"} <= groups.keys()
    counts = [(sum(g), len(g) - sum(g)) for g in groups.values()]
    return {
        "run": RUN.name,
        "solver_steps": stages,
        "questions": len(groups),
        "responses_per_question": cfg["rollouts"],
        "questions_by_rule_positive_count": dict(
            sorted(Counter(p for p, _ in counts).items())
        ),
        "verifier_final_decisions_by_rule_label": dict(sorted(verdicts.items())),
        "binary_filter_expectations": {
            "clean": expectations(counts, 0.0, 0.0),
            "FP-10": expectations(counts, 0.1, 0.0),
            "FN-10": expectations(counts, 0.0, 0.1),
        },
        "targeted_reference_checks": reference_checks(questions),
    }


if __name__ == "__main__":
    print(json.dumps(replay(), indent=2))
