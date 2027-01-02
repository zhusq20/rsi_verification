import itertools
import math
import statistics
import unittest

if __package__:
    from .verification_check import other_answers, same_answer, summarize
else:
    from verification_check import other_answers, same_answer, summarize


class LeakageCheck(unittest.TestCase):
    def test_distinct(self):
        for counts in (
            [0, 1, 2, 3, 4, 5, 6, 7, 8],
            [8] * 8,
            [0, 8, 8, 8],
            [1, 1, 1, 7],
        ):
            for k in range(1, len(counts) + 1):
                truth = statistics.mean(
                    math.prod(s / 8 for s in subset)
                    for subset in itertools.combinations(counts, k)
                )
                self.assertAlmostEqual(other_answers(counts, k), truth)

    def test_without_replacement(self):
        for s in range(9):
            mask = [1] * s + [0] * (8 - s)
            for k in (1, 2, 4, 8):
                self.assertAlmostEqual(
                    same_answer(s, k),
                    statistics.mean(map(all, itertools.combinations(mask, k))),
                )

    def test_paired_eligibility(self):
        row = summarize([[8, 0], [], [8], [8, 8, 8]], 2)
        self.assertEqual(row[1], 6)
        self.assertEqual(row[5], 2)
        self.assertAlmostEqual(row[4], 5 / 6)
        self.assertAlmostEqual(row[6], 0.75)
        self.assertAlmostEqual(row[7], 0.5)
