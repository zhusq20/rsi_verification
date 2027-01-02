"""Compute counterfactual pair counts only; never feed audit outcomes to build()."""

import random
from collections import Counter

from .interventions import build
from .replay import batches, run_policy, POLICIES, save_results


def bridge(seed, arm):
    scores = {}
    thin = random.Random(2026 + seed)
    for batch, order, tests, priority in batches(seed, arm):
        d, _ = run_policy(POLICIES["confirm4"], batch, order, tests, priority)
        m = [
            [[row[j] == "1" for j in tests[g][:4]] for row in group]
            for g, group in enumerate(batch)
        ]
        arms = build(m, order, d, thin)
        for name, pairs in arms.items():
            c = scores.setdefault(name, Counter())
            c["pairs"] += len(pairs)
            c["steps"] += bool(pairs)
            for g, (a, b) in pairs.items():
                assert not all(m[g][b])
                win = batch[g][a]
                c["pass10"] += win == "1" * 10
                c["fail4"] += not all(m[g][a])
                c["audit_wrong"] += "0" in win[8:]
    return scores


if __name__ == "__main__":
    save_results(bridge, "bridge.csv")
