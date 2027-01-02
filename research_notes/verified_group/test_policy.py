import itertools
import random
import unittest

from .policy import centered, decide
from .replay import ARMS


class Certification(unittest.TestCase):
    def test_every_partial_labeling_and_completion(self):
        for labels in itertools.product((True, False, None), repeat=4):
            w = centered(labels)
            p = labels.count(True)
            n = labels.count(False)
            self.assertAlmostEqual(sum(w), 0)
            self.assertAlmostEqual(sum(x * x for x in w), 4 * p * n / max(p + n, 1))
            for y in itertools.product((True, False), repeat=4):
                if any(a is not None and a != b for a, b in zip(labels, y)):
                    continue
                residual = [a - b for a, b in zip(centered(y), w)]
                # Orthogonal to every zero-sum vector on certified coordinates.
                for a, b in itertools.combinations(range(4), 2):
                    if labels[a] is not None and labels[b] is not None:
                        self.assertAlmostEqual(residual[a], residual[b])
                for i, x in enumerate(labels):
                    if x is None:
                        self.assertEqual(w[i], 0)
                        self.assertGreaterEqual(
                            sum(
                                v * v
                                for v in centered(
                                    labels[:i] + (y[i],) + labels[i + 1 :]
                                )
                            ),
                            sum(v * v for v in w) - 1e-10,
                        )

    def test_budget_signs_and_matched_traces(self):
        rng = random.Random(63)
        for size in [1, 29, 32]:
            order = [rng.sample(range(4), 4) for _ in range(size)]
            tests = [rng.sample(range(8), 8) for _ in range(size)]
            priority = rng.sample(range(size), size)
            for rate in (0, 0.45, 0.8, 0.95, 1):
                bits = [
                    [[rng.random() < rate for _ in range(8)] for _ in range(4)]
                    for _ in order
                ]
                traces = {}
                for arm in ARMS[:-1]:
                    observed = []

                    def ask(g, a, j):
                        observed.append((g, a, j, bits[g][a][j]))
                        return bits[g][a][j]

                    w, trail = decide(arm, ask, order, tests, priority)
                    self.assertEqual(observed, trail)
                    self.assertLessEqual(len(trail), 4 * size)
                    self.assertEqual(len(trail), len(set(t[:3] for t in trail)))
                    traces[arm] = trail
                    depth = 1 if arm == "rotate" else int(arm[-1])
                    for g, row in enumerate(w):
                        self.assertAlmostEqual(sum(row), 0)
                        if rate in (0, 1):
                            self.assertFalse(any(row))
                        for a, x in enumerate(row):
                            checks = [
                                (j, b)
                                for group, slot, j, b in trail
                                if group == g and slot == a
                            ]
                            self.assertTrue(
                                all(j in tests[g][:depth] for j, b in checks)
                            )
                            if x > 0:
                                self.assertEqual(len(checks), depth)
                                self.assertTrue(all(b for _, b in checks))
                            if x < 0:
                                self.assertTrue(any(not b for _, b in checks))
                self.assertEqual(traces["std8"], traces["group8"])
                for k in ("4", "8"):
                    self.assertEqual(traces["reuse" + k], traces["confirm" + k])
                    self.assertEqual(traces["pair" + k], traces["group" + k])

    def test_no_positive_on_incomplete_check(self):
        w, trail = decide(
            "group8", lambda g, a, j: a == 0, [list(range(4))], [list(range(8))], [0]
        )
        self.assertEqual(len(trail), 4)
        self.assertFalse(any(w[0]))

    def test_invalid_input(self):
        with self.assertRaises(ValueError):
            decide(
                "group8", lambda *_: True, [list(range(4))], [list(range(1, 9))], [0]
            )
        with self.assertRaises(TypeError):
            decide("group4", lambda *_: 1, [list(range(4))], [list(range(8))], [0])
