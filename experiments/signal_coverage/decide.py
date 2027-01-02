"""Boolean-only decision. The D quota is measured before completing the matrix."""

import random
from experiments.hidden_confirm.decide import permutations
from research_notes.hidden_pairs.policy import confirm
from research_notes.signal_coverage.interventions import build
from study import ARMS, BATCH, DRAWS, FIRST, LAST, MAX_CHECKS, SEEDS


def decide(arm, seed, step, query, target=None):
    assert arm in ARMS and seed in SEEDS and FIRST <= step <= LAST and target is None
    order, tests, priority = permutations(seed, step)
    seen = {}
    trail = []

    def ask(g, a, j):
        i = g * DRAWS + a
        assert j in tests[g][:4]
        if (i, j) not in seen:
            ok = query(i, j)
            assert type(ok) is bool
            seen[i, j] = ok
            trail.append([i, j + 1, ok])
        return seen[i, j]

    d, cost = confirm(ask, order, tests, priority, 4)
    assert cost == len(trail) <= BATCH * DRAWS
    matrix = [
        [[ask(g, a, j) for j in tests[g][:4]] for a in range(DRAWS)]
        for g in range(BATCH)
    ]
    assert len(trail) == MAX_CHECKS
    arms = build(
        matrix, order, d, random.Random(f"signal-coverage-p0-01/{seed}/{step}")
    )
    assert len(arms["D"]) == len(arms["L"]) <= len(arms["U"]) <= len(arms["H"])
    pairs = arms[arm]
    adv = [0.0] * (BATCH * DRAWS)
    for g, (a, b) in pairs.items():
        assert all(matrix[g][a]) and not all(matrix[g][b])
        adv[g * DRAWS + a], adv[g * DRAWS + b] = 1.0, -1.0
    recovered = sorted(arms["H"].keys() - arms["U"].keys())
    return dict(
        adv=adv,
        trail=trail,
        calls=len(trail),
        groups=len(pairs),
        available=len(arms["H"]),
        target=None,
        deficit=0,
        shadow={key: len(v) for key, v in arms.items()},
        d_calls=cost,
        recovered=recovered,
        chosen_recovered=len(pairs.keys() & set(recovered)),
    )
