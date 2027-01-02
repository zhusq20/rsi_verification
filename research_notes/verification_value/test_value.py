"""Small CPU checks only. They do not estimate Qwen's actual learning gains."""

import unittest
import itertools
import math
import torch
from value import A, gain, allocate, choose, History
from marginal import prices, labels, next_weights


class Checks(unittest.TestCase):
    def test_advantage(self):
        self.assertEqual(A[0], A[15])
        self.assertAlmostEqual(A[14][0], -1.5, places=5)
        for w, a, z in itertools.product(range(16), repeat=3):
            if w & a == a and a & z == z:
                direct = (math.dist(A[w], A[z]) ** 2 - math.dist(A[a], A[z]) ** 2) / 3
                self.assertAlmostEqual(gain(w, a, z)[0], direct)
        self.assertLess(gain(15, 7, 0)[0], 0)
        self.assertGreater(gain(1, 0, 0)[0], 0)

    def test_budget(self):
        opts = [[(1, 4, 5), (2, 2, 4)], [(1, 3, 4)], [(7, 1, -1)]]
        self.assertEqual(allocate(opts, 5), (2, 1, 0))
        self.assertEqual(allocate(opts, 0), (0, 0, 0))

    def test_learning(self):
        h = History()
        self.assertEqual(choose([(4, 4)], h, 4), (0,))
        # Extra test 2 uniquely recovers a useful contrast.
        ys = labels(15, [15, 14, 15], [-1, 0, 0, 0])
        h.record(4, 4, {s: (y,) for s, y in ys.items()})
        self.assertEqual(choose([(4, 4)], h, 4), (2,))
        self.assertEqual(choose([(4, 4)], h, 3), (0,))

    def test_marginal(self):
        rng = torch.Generator().manual_seed(99)

        def rnd(*shape):
            return torch.randn(*shape, dtype=torch.float64, generator=rng)

        def probe(t):
            return t.sin().mean()

        theta, m, v = rnd(41), rnd(41) * 0.01, rnd(41).square() * 0.003 + 0.0001
        rows = rnd(4, 41)
        lr = 0.002
        for scale in (0.03, 1.0):
            g = scale * rnd(41)

            # Check the actual PyTorch optimizer and a central directional difference.
            def actual(grad):
                p = torch.nn.Parameter(theta.clone())
                opt = torch.optim.AdamW([p], lr=lr, weight_decay=0.0)
                opt.state[p].update(
                    step=torch.tensor(23.0), exp_avg=m.clone(), exp_avg_sq=v.clone()
                )
                p.grad = grad.clone()
                torch.nn.utils.clip_grad_norm_([p], 1.0)
                opt.step()
                return p.detach()

            torch.testing.assert_close(
                next_weights(theta, g, m, v, 24, lr), actual(g), atol=1e-12, rtol=1e-12
            )
            price = prices(theta, g, m, v, 24, probe, rows, lr)
            for w in [15, 7, 1]:
                a = w & 6
                direction = (
                    torch.tensor([x - y for x, y in zip(A[a], A[w])], dtype=g.dtype)
                    @ rows
                    / 48
                )
                eps = 1.0e-4
                change = (
                    probe(actual(g + eps * direction))
                    - probe(actual(g - eps * direction))
                ) / (2 * eps)
                estimate = labels(w, [6, 7, 3], price)[1]
                self.assertAlmostEqual(float(change), estimate, places=10)


if __name__ == "__main__":
    unittest.main()
