"""Certification, cost and history tests. CPU only, no stored answers required."""

import random
import unittest
from collections import defaultdict
from .policy import select, History


class TestSelector(unittest.TestCase):
    def test_budget_and_witnesses(self):
        rng = random.Random(17)
        for method in (
            "coverage8",
            "extra4",
            "uniform",
            "priority",
            "second_test",
            "all_slots",
            "group8",
        ):
            past = {}
            for step in range(64):
                ids = rng.sample(range(45), 32)
                orders = [rng.sample(range(4), 4) for _ in ids]
                tests = [rng.sample(range(8), 8) for _ in ids]
                priority = rng.sample(range(32), 32)
                masks = [
                    [[rng.random() < p for _ in range(8)] for _ in range(4)]
                    for p in (
                        rng.choices([0, 0.4, 0.85, 1], k=32) if step else [1] * 32
                    )
                ]
                seen = defaultdict(dict)

                def query(g, a, j):
                    tag = (g, a)
                    self.assertEqual(j, tests[g][len(seen[tag])])
                    self.assertNotIn(j, seen[tag])
                    self.assertNotIn(False, seen[tag].values())
                    seen[tag][j] = masks[g][a][j]
                    return seen[tag][j]

                before = past.copy()
                weights, trace, change = select(
                    ids, orders, tests, priority, query, past, method=method
                )
                self.assertEqual(before, past)
                self.assertEqual(len(trace), 128)
                self.assertEqual(len(trace), sum(len(x) for x in seen.values()))
                for g, row in enumerate(weights):
                    self.assertAlmostEqual(sum(row), 0)
                    for a, w in enumerate(row):
                        if w > 0:
                            self.assertEqual(len(seen[g, a]), 8)
                            self.assertTrue(all(seen[g, a].values()))
                        if w < 0:
                            self.assertIn(False, seen[g, a].values())
                    if not step:
                        self.assertFalse(any(row))
                past.update(change)

    def test_cold_then_known_and_recovery(self):
        ids = list(range(32))
        args = (ids, [list(range(4)) for _ in ids], [list(range(8)) for _ in ids], ids)
        # All but one question already covered. A pass discovered in slot four.
        past = {q: History(1, 9, 1, 1, True) for q in ids[:-1]}

        def ask(g, a, j):
            return a == 3

        w, trace, delta = select(*args, ask, past)
        self.assertEqual(w[-1], [-0.5, -0.5, -0.5, 1.5])
        self.assertEqual(delta[31], History(1, 11, 1, 1, True))
        records = iter(trace)

        def replay(g, a, j):
            i, b, k, val = next(records)
            self.assertEqual((g, a, j), (i, b, k))
            return val

        self.assertEqual(select(*args, replay, past), (w, trace, delta))
        self.assertIsNone(next(records, None))

    def test_unknown_is_not_a_win(self):
        ids = list(range(32))

        def ask(g, a, j):
            return a == 0

        w, trace, delta = select(
            ids,
            [list(range(4)) for _ in ids],
            [list(range(8)) for _ in ids],
            ids,
            ask,
            {},
        )
        self.assertEqual(sum(any(row) for row in w), 64 // 7)
        self.assertFalse(any(w[9]))
        self.assertTrue(delta[9].passed_last)
        self.assertEqual(delta[9].hits, 0)
        self.assertEqual(len(trace), 128)


if __name__ == "__main__":
    unittest.main()
