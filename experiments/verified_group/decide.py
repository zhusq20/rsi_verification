"""Adapter for the same selector used by the offline study."""

from experiments.hidden_confirm.decide import permutations as permutations
from research_notes.verified_group.policy import decide as select
from study import ARMS, BATCH, DRAWS, FIRST, LAST, SEEDS


def decide(arm, seed, step, query, target=None):
    assert arm in ARMS and seed in SEEDS and FIRST <= step <= LAST and target is None
    order, tests, priority = permutations(seed, step)
    rows, raw = select(
        arm, lambda g, a, j: query(g * DRAWS + a, j), order, tests, priority
    )
    trail = [[g * DRAWS + a, j + 1, ok] for g, a, j, ok in raw]
    adv = [v for row in rows for v in row]
    groups = sum(any(row) for row in rows)
    assert len(adv) == BATCH * DRAWS and len(trail) <= 128
    assert all(abs(sum(row)) < 1e-8 for row in rows)
    assert all(
        sum(v != 0 for v in row) in ((0, 2) if arm == "pair8" else (0, 2, 3, 4))
        for row in rows
    )
    for i, v in enumerate(adv):
        if v > 0:
            assert {j for r, j, ok in trail if r == i and ok} == set(range(1, 9))
        elif v < 0:
            assert any(r == i and not ok for r, j, ok in trail)
    return dict(
        adv=adv,
        trail=trail,
        calls=len(trail),
        groups=groups,
        available=groups,
        target=None,
        deficit=0,
    )
