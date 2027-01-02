from itertools import product
from random import Random
import unittest

from policy import confirm, select, sequential


class TestPairs(unittest.TestCase):
    def replay(self, groups, depth, priority, mode):
        calls = set()
        n = len(groups)

        def query(g, i, j):
            self.assertNotIn((g, i, j), calls)
            self.assertLess(j, depth)
            calls.add((g, i, j))
            return groups[g][i] >> j & 1 == 1

        args = (query, [range(4)] * n, [range(depth)] * n, priority)
        verified = confirm if mode == "confirm" else sequential
        pairs, cost = (
            verified(*args, depth)
            if mode in ("confirm", "sequential")
            else select(*args, mode)
        )
        self.assertEqual(len(calls), cost)
        self.assertEqual(len(pairs), n)
        if mode != "full":
            self.assertLessEqual(cost, 4 * n)
        for g, pair in enumerate(pairs):
            if pair is not None:
                a, b = pair
                self.assertEqual(groups[g][a], 2**depth - 1)
                self.assertTrue(all((g, a, j) in calls for j in range(depth)))
                self.assertTrue(
                    any(
                        (g, b, j) in calls and not (groups[g][b] >> j & 1)
                        for j in range(depth)
                    )
                )
        return pairs

    def test_two(self):
        for mask in product(range(4), repeat=4):
            for mode in (
                "two",
                "random",
                "ties",
                "pass_first",
                "full",
                "confirm",
                "sequential",
            ):
                pairs = self.replay([mask], 2, [0], mode)
                if mode == "full":
                    self.assertEqual(pairs[0] is not None, 0 < mask.count(3) < 4)

    def test_large_batch(self):
        rng = Random(42)
        for depth in (2, 4, 8):
            for _ in range(100):
                groups = [
                    [
                        rng.choice([2**depth - 1, rng.randrange(2**depth)])
                        for i in range(4)
                    ]
                    for g in range(32)
                ]
                self.replay(groups, depth, rng.sample(range(32), 32), "confirm")

    def test_incomplete_candidate(self):
        self.assertEqual(self.replay([[0, 255, 255, 255]], 8, [0], "confirm"), [None])
