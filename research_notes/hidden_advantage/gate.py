"""Group-level verifier for binary all-tests-pass GRPO. No model dependency."""

from math import sqrt
from statistics import stdev


def verify(valid, test, survival, draw):
    """Return advantage coefficients. test(i, j) must return a bool or raise.

    survival[j] is the marginal probability of probing test j (zero indexed)
    while everyone has passed. Use one independent Uniform[0,1) draw per group.
    Zero survival at a late depth implements biased deterministic truncation.
    """
    if len(valid) < 2 or not survival or not 0 <= draw < 1:
        raise ValueError("invalid group, test count, or draw")
    if survival[0] != 1 or any(a < b or b < 0 for a, b in zip(survival, survival[1:])):
        raise ValueError("survival must decrease from 1")
    alive = list(valid)
    zeros = [0.0] * len(valid)
    probability = 1.0 if not all(alive) else None
    for j, reach in enumerate(survival):
        if probability is None and draw >= reach:
            return zeros
        for i, passed in enumerate(alive):
            if passed:
                result = test(i, j)
                if type(result) is not bool:
                    raise ValueError("unknown test outcome")
                alive[i] = result
        if not any(alive):
            return zeros
        if probability is None and not all(alive):
            probability = reach
    if all(alive):
        return zeros
    avg = sum(alive) / len(alive)
    denom = (stdev(map(int, alive)) + 1e-6) * probability
    return [(int(r) - avg) / denom for r in alive]


def check():
    from itertools import product
    import numpy as np

    # -1 is invalid, 0..2 count leading passes, 3 passes the whole suite.
    for depths in product(range(-1, 4), repeat=4):

        def run(survival, u):
            seen = [0] * 4

            def test(i, j):
                assert j == seen[i] and j <= depths[i]
                seen[i] += 1
                return depths[i] > j

            adv = verify([d >= 0 for d in depths], test, survival, u)
            return np.array(adv), sum(seen)

        y = np.array(depths) == 3
        target = (y - y.mean()) / (y.std(ddof=1) + 1e-6)
        cost = sum(min(3, d + 1) for d in depths)
        np.testing.assert_allclose(run([1.0] * 3, 0.5)[0], target)
        for cutoff in (1, 2, 3):
            adv, calls = run([1.0] * cutoff + [0.0] * (3 - cutoff), 0.5)
            split = min(depths) < cutoff
            assert calls == (cost if split else 4 * cutoff)
            np.testing.assert_allclose(adv, target * split)
        p = [1 / sqrt(j) for j in (1, 2, 3)] + [0.0]
        mean = np.zeros(4)
        for high, low in zip(p, p[1:]):
            v, calls = run(p[:-1], (high + low) / 2)
            assert calls <= cost and not np.any(v[~y] > 0)
            mean += v * (high - low)
        np.testing.assert_allclose(mean, target, atol=1e-12)
    print("625 groups passed")


if __name__ == "__main__":
    check()
