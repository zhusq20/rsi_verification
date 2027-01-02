"""Only the Boolean callback can affect selection. Rows are in (question, slot) order."""

import random
import statistics

from research_notes.hidden_pairs.policy import confirm, sequential
from study import ARMS, BATCH, DRAWS


def permutations(seed, step):
    rng = random.Random(f"hidden-confirm-01/{seed}/{step}")
    order = [rng.sample(range(DRAWS), DRAWS) for _ in range(BATCH)]
    tests = [rng.sample(range(8), 8) for _ in range(BATCH)]
    return order, tests, rng.sample(range(BATCH), BATCH)


def decide(arm, seed, step, query, target=None):
    assert arm in ARMS and (target is not None) == (arm == "matched")
    order, tests, priority = permutations(seed, step)
    trail = []
    seen = set()

    def ask(g, a, j):
        i = g * DRAWS + a
        assert (i, j) not in seen and 0 <= j < 8 and len(seen) < BATCH * DRAWS
        seen.add((i, j))
        ok = query(i, j)
        assert type(ok) is bool
        trail.append([i, j + 1, ok])
        return ok

    adv = [0.0] * (BATCH * DRAWS)
    if arm in ("confirm4", "sequential4"):
        select = confirm if arm == "confirm4" else sequential
        pairs, calls = select(ask, order, tests, priority, 4)
        assert calls == len(trail)
        if arm == "confirm4":
            assert calls >= 96
        possible = sum(p is not None for p in pairs)
    else:
        pairs = [None] * BATCH
        for g in range(BATCH):
            rewards = [int(ask(g, a, tests[g][0])) for a in range(DRAWS)]
            if len(set(rewards)) == 1:
                continue
            pos, neg = (next(a for a in order[g] if rewards[a] == v) for v in (1, 0))
            pairs[g] = (pos, neg)
            if arm == "rotate":
                mean = statistics.mean(rewards)
                sd = statistics.stdev(rewards)
                adv[4 * g : 4 * g + 4] = [(v - mean) / (sd + 1e-6) for v in rewards]
        active = [g for g in priority if pairs[g] is not None]
        possible = len(active)
        if arm == "matched":
            assert target >= 0
            for g in active[target:]:
                pairs[g] = None

    groups = sum(p is not None for p in pairs)
    if arm != "rotate":
        for g, pair in enumerate(pairs):
            if pair is None:
                continue
            pos, neg = pair
            adv[4 * g + pos] = 1.0
            adv[4 * g + neg] = -1.0
    depth = 4 if arm in ("confirm4", "sequential4") else 1
    for i, a in enumerate(adv):
        if a > 0:
            assert [(j, ok) for k, j, ok in trail if k == i] == [
                (j + 1, True) for j in tests[i // 4][:depth]
            ]
        elif a < 0:
            assert any(k == i and not ok for k, j, ok in trail)
            if arm == "confirm4":
                assert [i, tests[i // 4][0] + 1, False] in trail
    assert abs(sum(adv)) < 1e-8
    return dict(
        adv=adv,
        trail=trail,
        groups=groups,
        available=possible,
        calls=len(trail),
        target=target,
        deficit=0 if target is None else target - groups,
    )
