import unittest

import numpy as np
from rollout_schedule import partial, replay


class TestSchedule(unittest.TestCase):
    def test_no_queue(self):
        x = np.full((32, 4, 8, 4), 2048)
        for extra in [0, 1, 2, 4]:
            report, used = partial(x, 128, extra)
            self.assertEqual(report, replay(x))
            np.testing.assert_array_equal(
                used, np.tile(np.arange(32).repeat(8), (4, 1))
            )

    def test_capacity(self):
        x = np.full((2, 4, 8, 4), 128)
        x[0, :, 0, 0] = 2048
        report = replay(x, 128, 128)
        self.assertEqual(report["rounds"], 2048)
        self.assertEqual(report["fully_precomputed_steps"], 1)
        self.assertEqual(report["old_answers"], 0.5)

    def test_invariants(self):
        rng = np.random.default_rng(1709)
        for n in [2, 16, 32]:
            a, b = rng.integers(1, 2049, (2, n, 4, 8, 4))
            self.assertEqual(partial(a, 128, 0)[0], replay(a))
            for extra in [1, 2, 4]:
                x, u = partial(a, 128, extra, b)
                y, v = partial(b, 128, extra, a)
                np.testing.assert_array_equal(u, v)
                self.assertEqual(x["rounds"], y["rounds"])
                self.assertEqual(x["steps"], n)
                self.assertLessEqual(x["old_answers"], extra / 8)
                self.assertLessEqual(x["mixed_answers"], x["old_answers"])
                self.assertLessEqual(x["old_tokens"], 1.0)


if __name__ == "__main__":
    unittest.main()
