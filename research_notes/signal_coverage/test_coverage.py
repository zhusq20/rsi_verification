import itertools
import random
import unittest
from research_notes.hidden_pairs.policy import confirm
from .policy import screen
from .interventions import build


class TestCoverage(unittest.TestCase):
    def test_classes(self):
        for categories in itertools.product(["0000", "1000", "1111"], repeat=4):
            matrix = [[x == "1" for x in m] for m in categories]
            w = categories.count("1000") + categories.count("1111")
            k = categories.count("1111")
            arms = build([matrix], [[0, 1, 2, 3]], [None], random.Random(5))
            self.assertEqual(bool(arms["W"]), 0 < w < 4)
            self.assertEqual(bool(arms["U"]), 0 < k and w < 4)
            self.assertEqual(bool(arms["H"]), 0 < k < 4)
            if arms["W"]:
                a, b = arms["W"][0]
                c, d = arms["X"][0]
                self.assertEqual(b, d)
                if a != c:
                    self.assertFalse(all(matrix[a]))
                    self.assertTrue(all(matrix[c]))

    def test_budget_and_nesting(self):
        rng = random.Random(137)
        for _ in range(200):
            r = range(32)
            order = [rng.sample(range(4), 4) for _ in r]
            t = [rng.sample(range(8), 8) for _ in r]
            priority = rng.sample(r, 32)
            b = [
                [[rng.random() < p for _ in range(8)] for _ in range(4)]
                for p in [rng.random() for _ in r]
            ]
            m = [
                [[row[j] for j in t[g][:4]] for row in group]
                for g, group in enumerate(b)
            ]

            def query(g, a, j):
                self.assertIn(j, t[g][:4])
                self.assertNotIn((g, a, j), paid)
                self.assertLess(len(paid), 128)
                paid[g, a, j] = b[g][a][j]
                return paid[g, a, j]

            for method in (confirm, screen):
                paid = {}
                pairs, cost = method(
                    query, order, t, priority, *([4] if method is confirm else [])
                )
                self.assertEqual(len(paid), cost)
                for g, p in enumerate(pairs):
                    if p:
                        a, c = p
                        self.assertTrue(all(paid[g, a, j] for j in t[g][:4]))
                        self.assertTrue(
                            any(paid.get((g, c, j)) is False for j in t[g][:4])
                        )
                if method is confirm:
                    arms = build(m, order, pairs, rng)
                    self.assertEqual(len(arms["D"]), len(arms["L"]))
                    self.assertLessEqual(arms["D"].items(), arms["U"].items())
                    self.assertLessEqual(arms["U"].items(), arms["H"].items())
                    self.assertEqual(arms["X"].keys(), arms["W"].keys())
                    self.assertEqual(
                        arms["HN"].items() - arms["H"].items(),
                        arms["X"].items() - arms["U"].items(),
                    )

    def test_rescue(self):
        # First test never separates. Slot 3 fails test 2, others pass.
        def query(g, a, j):
            return not (a == 2 and j == 1)

        args = (
            query,
            [list(range(4)) for _ in range(8)],
            [list(range(4)) for _ in range(8)],
            list(range(8)),
        )
        self.assertFalse(any(confirm(*args, 4)[0]))
        self.assertTrue(any(screen(*args)[0]))
