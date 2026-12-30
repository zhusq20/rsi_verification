"""Exact enumeration checks for the identities in EMPIRICAL_zh.md.

A tabular softmax policy over a few programs stands in for the model. Every
group of four independent draws is enumerated, so the checks are exact up to
floating point. No run records are needed.
"""

import itertools
import random
import unittest
from math import comb, exp, sqrt

DEPTH = 4
PROGRAMS = 6
GROUP = 4


def policy(rng):
    weights = [exp(rng.gauss(0, 1)) for _ in range(PROGRAMS)]
    total = sum(weights)
    pi = [w / total for w in weights]
    # First failing test of each program. DEPTH + 1 means it passes the prefix.
    first_fail = [rng.randint(1, DEPTH + 1) for _ in range(PROGRAMS)]
    first_fail[0], first_fail[1] = DEPTH + 1, 1
    passes = [f == DEPTH + 1 for f in first_fail]
    strict = [passes[y] and rng.random() < 0.6 for y in range(PROGRAMS)]
    return pi, first_fail, passes, strict


def mass(pi, mask):
    return sum(p for p, m in zip(pi, mask) if m)


def grad_mass(pi, mask):
    """Gradient of P(mask) with respect to the logits."""
    total = mass(pi, mask)
    return [p * (m - total) for p, m in zip(pi, mask)]


def grad_log(pi, y):
    """Gradient of log pi(y) with respect to the logits."""
    return [(z == y) - p for z, p in enumerate(pi)]


def groups(pi):
    for group in itertools.product(range(PROGRAMS), repeat=GROUP):
        prob = 1.0
        for y in group:
            prob *= pi[y]
        yield group, prob


class PairIdentities(unittest.TestCase):
    def assertVector(self, left, right):
        for a, b in zip(left, right):
            self.assertAlmostEqual(a, b, places=9)

    def test_sequential_rule(self):
        rng = random.Random(0)
        for _ in range(12):
            pi, first_fail, passes, strict = policy(rng)
            p, p_strict = mass(pi, passes), mass(pi, strict)
            q = 1 - p
            cost_one = [min(f, DEPTH) for f in first_fail]
            tau = sum(a * c for a, c in zip(pi, cost_one))
            update = [0.0] * PROGRAMS
            paired = checked = cost = good = bad = 0.0
            for group, prob in groups(pi):
                winner = loser = None
                for y in group:
                    checked += prob
                    cost += prob * cost_one[y]
                    if passes[y] and winner is None:
                        winner = y
                    if not passes[y] and loser is None:
                        loser = y
                    if winner is not None and loser is not None:
                        break
                if winner is None or loser is None:
                    continue
                paired += prob
                good += prob * strict[winner]
                bad += prob * (not strict[winner])
                plus, minus = grad_log(pi, winner), grad_log(pi, loser)
                update = [u + prob * (a - b) for u, a, b in zip(update, plus, minus)]
            weight = 4 - 2 * p * q
            self.assertAlmostEqual(paired, p * q * weight)
            self.assertAlmostEqual(good, p_strict * q * weight)
            self.assertAlmostEqual(bad, (p - p_strict) * q * weight)
            self.assertAlmostEqual(checked, 4 - 5 * p * q)
            self.assertAlmostEqual(cost, tau * (4 - 5 * p * q))
            self.assertVector(update, [weight * g for g in grad_mass(pi, passes)])

    def test_confirm_rule(self):
        rng = random.Random(1)
        for _ in range(12):
            pi, first_fail, passes, _ = policy(rng)
            first = [f > 1 for f in first_fail]
            p_deep, p_first = mass(pi, passes), mass(pi, first)
            update = [0.0] * PROGRAMS
            event = 0.0
            for group, prob in groups(pi):
                screened = group[:3]
                losers = [y for y in screened if not first[y]]
                winners = [y for y in screened if passes[y]]
                if not losers or not winners:
                    continue
                event += prob
                plus, minus = grad_log(pi, winners[0]), grad_log(pi, losers[0])
                update = [u + prob * (a - b) for u, a, b in zip(update, plus, minus)]
            expected = 1 - p_first**3 - (1 - p_deep) ** 3 + (p_first - p_deep) ** 3
            self.assertAlmostEqual(event, expected)
            deep, shallow = grad_mass(pi, passes), grad_mass(pi, first)
            self.assertVector(
                update,
                [event * (a / p_deep + b / (1 - p_first)) for a, b in zip(deep, shallow)],
            )

    def test_full_group_weight(self):
        for p in (0.05, 0.3, 0.5, 0.8):
            q = 1 - p
            total = 0.0
            for m in (1, 2, 3):
                spread = sqrt(m * (GROUP - m) / 12)
                prob = comb(GROUP, m) * p**m * q ** (GROUP - m)
                total += prob * m * (1 - m / GROUP) / spread / p
                total += prob * (GROUP - m) * (m / GROUP) / spread / q
            self.assertAlmostEqual(total, 6 - (12 - 6 * sqrt(3)) * p * q)


class GroupMonotonicity(unittest.TestCase):
    @staticmethod
    def chance(count, strict):
        return strict / count if 0 < count < GROUP else 0.0

    def test_strict_selection_never_drops(self):
        for strict in range(GROUP + 1):
            for before in range(strict, GROUP + 1):
                for after in range(strict, before + 1):
                    self.assertGreaterEqual(
                        self.chance(after, strict), self.chance(before, strict)
                    )

    def test_wrong_selection_can_rise(self):
        # Four wrong programs all pass the prefix, then one more test removes two.
        wrong = lambda count, strict: self.chance(count, count - strict)
        self.assertEqual(wrong(4, 0), 0.0)
        self.assertEqual(wrong(2, 0), 1.0)


if __name__ == "__main__":
    unittest.main()
