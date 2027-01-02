"""Decompose expected hits and audited passes for alternative tie-breaking rules.

All allocations are post-hoc diagnostics on saved batches. Their inputs are prompt
keys, the number of earlier double passes and the number of visits with such a pass.
The extra test outcomes are joined only after the weights have been fixed.
"""

import argparse
from collections import Counter, defaultdict
from math import isclose

from diagnostics import RESULTS, grade_weights, table, write_csv
from freeze import SEED
from selection import QUOTA, FIRST, LAST


def probabilities(universe, target, support, rule):
    """Expected slots under uniform random tie breaking and uniform filling."""
    if rule == "uniform":
        return grade_weights(universe, set())
    if rule == "priority":
        return grade_weights(universe, target)
    if rule.startswith("require_"):
        count = int(rule[-1])
        return grade_weights(universe, {k for k in target if support[k][0] >= count})
    assert rule == "rank_support"
    if len(target) <= QUOTA:
        return grade_weights(universe, target)
    buckets = defaultdict(list)
    for k in target:
        buckets[support[k]].append(k)
    quota = QUOTA
    out = dict.fromkeys(universe, 0.0)
    for rank in sorted(buckets, reverse=True):
        prompts = buckets[rank]
        n = min(quota, len(prompts))
        for k in prompts:
            out[k] = n / len(prompts)
        quota -= n
        if not quota:
            break
    assert isclose(sum(out.values()), QUOTA)
    return out


def evaluate(folder):
    data = table(folder / "prompt_weights.csv")
    support = {
        (r["id"], int(r["show"])): (int(r["past_visits"]), int(r["past_wins"]))
        for r in data
    }
    events = defaultdict(set)
    for r in table(folder / "events.csv"):
        k = (r["id"], int(r["show"]))
        assert int(r["covered"]) == int(k in support)
        if k in support:
            events[int(r["step"])].add(k)
    rows = []
    for rule in (
        "uniform",
        "priority",
        "rank_support",
        "require_2",
        "require_3",
        "require_4",
    ):
        hits = Counter()
        slots = Counter()
        for step in range(FIRST, LAST + 1):
            target = events[step]
            weights = probabilities(support, target, support, rule)
            hits.update({k: weights[k] for k in target})
            slots.update(weights)
        assert isclose(slots.total(), 200)
        if rule == "priority":
            assert all(
                isclose(
                    slots[r["id"], int(r["show"])],
                    float(r["target_expected"]),
                    abs_tol=1.0e-9,
                )
                for r in data
            )
        passed = {(r["id"], int(r["show"])): int(r["strict"]) for r in data}
        hit_pass = sum(x * passed[k] for k, x in hits.items())
        total_pass = sum(x * passed[k] for k, x in slots.items())
        rows.append(
            dict(
                trajectory=folder.name,
                rule=rule,
                hit_slots=hits.total(),
                hit_pass=hit_pass,
                hit_fail=hits.total() - hit_pass,
                other_slots=slots.total() - hits.total(),
                other_pass=total_pass - hit_pass,
                total_pass=total_pass,
                overall_pct=total_pass / 2.0,
                hit_pct=hit_pass / hits.total() * 100 if hits.total() else None,
            )
        )
    assert isclose(rows[1]["hit_slots"], rows[2]["hit_slots"])
    return rows


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--online", action="store_true")
    a = p.parse_args()
    for name in [f"online-{SEED}-{m}" for m in "SRT"] if a.online else ["fixed-A"]:
        folder = RESULTS / name
        rows = evaluate(folder)
        write_csv(folder / "allocation.csv", rows)
        for r in rows:
            print(
                name,
                r["rule"],
                *(round(r[k], 2) for k in ("hit_slots", "hit_pass", "total_pass")),
            )
