"""Replay one naturally occurring error from the untrained Qwen3-4B-Base sample."""

import json
from collections import Counter
from math import isqrt
from pathlib import Path

from examples.reward_function.math import compute_score


def divisors(n):
    return {v for d in range(1, isqrt(n) + 1) if n % d == 0 for v in (d, n // d)}


def valid(n):
    factors = divisors(n)
    total = sum(factors)
    return len(factors) == 12 and isqrt(total) ** 2 == total


def replay():
    row = json.loads((Path(__file__).parent / "results/divisors.json").read_text())
    # The nine stored answers here are integers or the literal missing-answer marker.
    top, count = Counter(row["results"]).most_common(1)[0]
    assert top == row["answer"] and count / len(row["results"]) == row["score"]
    assert top not in ("", "None") and 0.3 <= row["score"] <= 0.8
    truth = next(i for i in range(1, 10000) if valid(i))
    labels = [int(top), truth]
    probes = [rf"\boxed{{{n}}}" for n in labels]
    scores = compute_score(probes, [top, top])
    assert len(divisors(int(top))) == 18 and truth == 364
    assert [s["overall"] for s in scores] == [0.9, 0.0]
    return {"votes_for_top_answer": count, "samples": len(row["results"]),
            "pseudo_label": int(top), "smallest_solution": truth,
            "divisor_sum": sum(divisors(truth)), "probe_rewards": dict(zip(labels, scores))}


if __name__ == "__main__":
    print(json.dumps(replay(), indent=2))
