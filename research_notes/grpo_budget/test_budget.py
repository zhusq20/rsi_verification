"""Check closed forms against complete enumeration, including tied rewards."""

import itertools
import math
import statistics
import unittest


if __package__:
    from .budget import EPS, counterexample, moments, signal, solve
    from .replay import finite_mass
else:
    from budget import EPS, counterexample, moments, signal, solve
    from replay import finite_mass


def direct(row):
    rewards, scores = zip(*row)
    mean = statistics.mean(rewards)
    sd = statistics.stdev(rewards)
    return sum((r - mean) * z / (sd + EPS) for r, z in row) / len(row)


class TestGRPO(unittest.TestCase):
    def test_moments(self):
        # Uniform distribution over four outcomes. Both classes have nonzero variance.
        atoms = [(0, -2), (0, 0), (1, -1), (1, 3)]
        for g in range(2, 6):
            exact = [direct(row) for row in itertools.product(atoms, repeat=g)]
            mu, var = moments(g, 0.5, 2.0, 4.0, 1.0)
            self.assertAlmostEqual(mu, statistics.mean(exact))
            self.assertAlmostEqual(var, statistics.pvariance(exact))
        for r in (0, 1):
            self.assertEqual(moments(4, r, 0), (0, 0))

    def test_counterexample(self):
        for a in (0.25, 0.75):
            policies = []
            for g, k in [(2, 1), (3, 1), (4, 1), (2, 2)]:
                high, low = 0.8**k, 0.2**k
                states = [
                    (1, 1, 0.2),
                    (1, -a, 0.4 * high),
                    (0, -a, 0.4 * (1 - high)),
                    (1, a - 0.5, 0.4 * low),
                    (0, a - 0.5, 0.4 * (1 - low)),
                ]
                empirical = 0.0
                for group in itertools.product(states, repeat=g):
                    prob = math.prod(x[2] for x in group)
                    empirical += prob * direct([x[:2] for x in group])
                self.assertAlmostEqual(0.2 * empirical, counterexample(a, g, k))
                policies.append((empirical, g, k))
            self.assertEqual(max(policies)[1:], (4, 1) if a == 0.25 else (2, 2))

    def test_search(self):
        for b, p, q in itertools.product(
            (6, 12, 23, 60), (0.1, 0.5, 0.9), (0, 0.3, 0.99)
        ):
            for eps in (0.0, EPS):
                result = solve(p, q, b, 1, 2, eps=eps)
                brute = max(
                    signal(g, k, p, q, eps)
                    for g in range(2, b + 1)
                    for k in range(1, b + 1)
                    if g * (1 + 2 * k) <= b
                )
                self.assertAlmostEqual(result[0], brute)
                self.assertLessEqual(result[1] * (1 + 2 * result[2]), b)
        with self.assertRaises(ValueError):
            solve(0.2, 0.5, 3, 1, 1)

    def test_finite_population(self):
        for a in range(7):
            for c in range(a + 1):
                for g in (2, 3, 4):
                    masses = finite_mass(6, a, c, g)
                    rows = list(itertools.combinations(range(6), g))
                    for i, test in enumerate((lambda j: j < c, lambda j: c <= j < a)):
                        mean = statistics.mean(
                            direct([(int(j < a), int(test(j))) for j in group])
                            for group in rows
                        )
                        self.assertAlmostEqual(mean, masses[i])


if __name__ == "__main__":
    unittest.main()
