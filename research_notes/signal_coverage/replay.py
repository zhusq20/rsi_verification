"""Offline only. Run from project root with python -B -m research_notes.signal_coverage.replay."""

import csv
from collections import Counter
from functools import partial
from pathlib import Path
import random

from experiments.verification_depth.replay_depth import read_groups
from research_notes.hidden_pairs.policy import confirm, sequential
from .policy import screen

HERE = Path(__file__).resolve().parent
TRIALS = 64
POLICIES = {
    "one": partial(sequential, depth=1),
    "confirm4": partial(confirm, depth=4),
    "two": partial(screen, alternate=False, prioritize=False),
    "priority": partial(screen, alternate=False),
    "alternate": partial(screen, prioritize=False),
    "both": screen,
}


def run_policy(policy, batch, order, tests, priority):
    paid = {}

    def query(g, a, j):
        key = g, a, j
        assert 0 <= j < 8 and key not in paid and len(paid) < 128
        paid[key] = batch[g][a][j] == "1"
        return paid[key]

    pairs, calls = policy(query, order, tests, priority)
    assert calls == len(paid) and len(pairs) == len(batch)
    return pairs, paid


def evaluate(batch, order, tests, priority, scores):
    # A reference lottery using a random winner from each complete four-test group.
    # The first test of that same suite determines weak comparison eligibility.
    first_equal = []
    for g, group in enumerate(batch):
        w = sum(m[tests[g][0]] == "1" for m in group)
        k = sum(all(m[j] == "1" for j in tests[g][:4]) for m in group)
        s = group.count("1" * 10)
        first_equal.append(w == 4)
        row = scores["full4"]
        row["weak_only"] += 0 < w < 4 and k == 0
        row["swappable"] += 0 < k < w < 4
        row["weak_active"] += 0 < w < 4
        if 0 < k < 4:
            row["pairs"] += 1
            row["pass10"] += s / k
            row["hidden_pairs"] += w == 4
            row["hidden_good"] += s / k if w == 4 else 0
    baseline = set()
    for name, policy in POLICIES.items():
        pairs, paid = run_policy(policy, batch, order, tests, priority)
        row = scores[name]
        row["queries"] += len(paid)
        good = set()
        for g, pair in enumerate(pairs):
            if pair is None:
                continue
            pos, neg = pair
            suite = tests[g][: 1 if name == "one" else 4]
            assert pos != neg and all(paid[g, pos, j] for j in suite)
            assert any(paid.get((g, neg, j)) is False for j in suite)
            m = batch[g][pos]
            clean = m == "1" * 10
            if clean:
                good.add(g)
            row["pairs"] += 1
            row["pass10"] += clean
            row["fail10"] += not clean
            row["audit_wrong"] += "0" in m[8:]
            row["hidden_pairs"] += first_equal[g]
            row["hidden_good"] += first_equal[g] and clean
            row["other_good"] += not first_equal[g] and clean
        if name == "confirm4":
            baseline = good
        elif name != "one":
            row["gain_vs_confirm"] += len(good - baseline)
            row["loss_vs_confirm"] += len(baseline - good)


def batches(seed, arm):
    """Use exactly the same draws and test order in both replays."""
    groups = read_groups(seed, arm)
    rng, extra = random.Random(42200 + seed), random.Random(2100 + seed)
    for _ in range(TRIALS):
        for offset in range(4):
            epoch = groups[offset::4]
            rng.shuffle(epoch)
            for start in range(0, 512, 32):
                batch = epoch[start : start + 32]
                order = [rng.sample(range(4), 4) for _ in batch]
                prefix = [rng.sample(range(8), 2) for _ in batch]
                priority = rng.sample(range(32), 32)
                tests = [
                    t + extra.sample(sorted(set(range(8)) - set(t)), 6) for t in prefix
                ]
                yield batch, order, tests, priority


def replay(seed, arm):
    scores = {name: Counter() for name in ["full4", *POLICIES]}
    for batch, order, tests, priority in batches(seed, arm):
        evaluate(batch, order, tests, priority, scores)
    return scores


def save_results(analyze, name_csv):
    rows = []
    for arm in ("p2/stay", "base", "p2/trunk", "p2/switch"):
        pooled = {}
        for seed in (42, 137):
            scores = analyze(seed, arm)
            for name, c in scores.items():
                pooled.setdefault(name, Counter()).update(c)
                rows.append(
                    dict(
                        stage=arm,
                        seed=seed,
                        method=name,
                        **{k: v / TRIALS for k, v in c.items()},
                    )
                )
        for name, c in pooled.items():
            rows.append(
                dict(
                    stage=arm,
                    seed="mean",
                    method=name,
                    **{k: v / (2 * TRIALS) for k, v in c.items()},
                )
            )
        print(arm, flush=True)
    with (HERE / name_csv).open("w", newline="") as out:
        w = csv.DictWriter(
            out,
            fieldnames=list(dict.fromkeys(k for r in rows for k in r)),
            lineterminator="\n",
        )
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    save_results(replay, "summary.csv")
