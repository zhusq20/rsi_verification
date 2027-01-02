"""Small finite populations whose possible draws and two-slot lotteries can all be enumerated."""

from itertools import permutations, product
from math import prod
import pytest
from candidate_budget import chances, combine, batch, RULES
from verification.budget import sequence, cap


def test_hurdles():
    for n in range(1, 7):
        for b in range(n + 1):
            for c in range(b + 1):
                pool = [2] * c + [1] * (b - c) + [0] * (n - b)
                for k in range(1, n + 1):
                    counts = [0, 0, 0, 0]
                    for i, v in enumerate(permutations(pool, k), 1):
                        counts[0] += any(v)
                        counts[1] += next((j for j in v if j), 0) == 2
                        counts[2] += 2 in v
                        counts[3] += 2 in v and 0 in v
                    truth = [x / i for x in counts]
                    assert chances(b, c, k, n) == pytest.approx(truth)
                    assert sequence(n - b, b - c, c, k) == pytest.approx(truth)


def test_orders():
    assert chances(0, 0, 4) == (0, 0, 0, 0)
    assert chances(12, 12, 4) == (1, 1, 1, 0)
    assert chances(6, 6, 12) == (1, 1, 1, 1)
    for a, g in ((0, 0), (1, 0), (1, 1)):
        for b in range(13):
            for c in range(b + 1):
                r = combine(
                    dict(archive=a, old_strict=g, joint=b, strict=c), 12, "strict"
                )
                assert r["archive_first_q"] == (g if a else r["draw_q"])
                assert r["draw_first_q"] == (r["draw_q"] if b else g)
                assert r["oracle"] == int(bool(c or g))
    with pytest.raises(AssertionError):
        chances(1, 2, 4)


def test_cap():
    desc = [(1, 1, 3, 1), (1, 0, 2, 0), (0, 0, 5, 3), (0, 0, 4, 1), (1, 1, 10, 4)]
    for k in (1, 2, 4, 8, 12):
        allocation = [
            combine(dict(archive=a, old_strict=g, joint=b, strict=c), k, "strict")
            for a, g, b, c in desc
        ]
        result = batch(allocation)
        for f in RULES:
            probs = [
                (1 - t[f + "_p"], t[f + "_p"] - t[f + "_q"], t[f + "_q"])
                for t in allocation
            ]
            matches = good = 0.0
            for flags in product(range(3), repeat=len(desc)):
                weight = prod(p[u] for p, u in zip(probs, flags, strict=True))
                n = sum(bool(t) for t in flags)
                matches += weight * min(2, n)
                if n:
                    good += weight * flags.count(2) * min(1, 2 / n)
            assert matches == pytest.approx(result[f + "_matches"])
            assert good == pytest.approx(result[f + "_verified"])
            assert cap([(x + y, y) for _, x, y in probs]) == pytest.approx(
                (matches, good)
            )
