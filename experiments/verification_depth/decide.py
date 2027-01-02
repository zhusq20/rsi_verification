"""Depth is the only difference across sequential selectors."""

from experiments.hidden_confirm.decide import permutations
from research_notes.hidden_pairs.policy import sequential
from study import ARMS, BATCH, DRAWS


def decide(arm, seed, step, query, target=None):
    assert arm in ARMS and target is None
    k = int(arm[-1])
    order, tests, priority = permutations(seed, step)
    trail = []
    seen = set()

    def ask(g, a, j):
        i = g * DRAWS + a
        assert 0 <= j < 8 and (i, j) not in seen and len(trail) < BATCH * DRAWS
        seen.add((i, j))
        passed = query(i, j)
        assert type(passed) is bool
        trail.append([i, j + 1, passed])
        return passed

    pairs, calls = sequential(ask, order, tests, priority, k)
    assert calls == len(trail)
    adv = [0.0] * (BATCH * DRAWS)
    groups = 0
    for g, pair in enumerate(pairs):
        if pair is None:
            continue
        pos, neg = [g * DRAWS + a for a in pair]
        assert [(j, ok) for i, j, ok in trail if i == pos] == [
            (j + 1, True) for j in tests[g][:k]
        ]
        assert any(i == neg and not ok for i, j, ok in trail)
        adv[pos], adv[neg] = 1.0, -1.0
        groups += 1
    return dict(
        adv=adv,
        trail=trail,
        groups=groups,
        available=groups,
        calls=calls,
        target=None,
        deficit=0,
    )
