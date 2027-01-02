import unittest
import numpy as np
from sklearn.metrics import roc_auc_score
from fit import coefficients, label, weights
from report import target, within, boot, METHODS


class ProbeChecks(unittest.TestCase):
    def test_labels(self):
        self.assertEqual(label("1111111100"), label("1111111111"))
        self.assertEqual(label("1111111011"), -1)
        self.assertEqual(target("1111111100", "normal"), 0)
        for m in ["1011111111", "11111111E0", "1111T11101"]:
            self.assertIsNone(target(m, "normal"))
            self.assertEqual(target(m, "broad"), 0)

    def test_ties_and_order(self):
        y = np.array([1, 0, 0, 1])
        x = np.array([[1, 0], [0, 0], [1, 0], [1, 2]])
        np.testing.assert_allclose(within(y, x), [roc_auc_score(y, v) for v in x.T])

    def test_primal_dual(self):
        x = np.array([[1.0, 1], [1, 1], [2, 4], [0, 3]])
        w = weights(["q", "q", "r", "s"])
        y = np.array([-1, -1, 1, 1])
        a, b = coefficients(x @ x.T, y, w)
        design = np.column_stack((x, np.ones(4)))
        ref = np.linalg.solve(
            design.T @ (w[:, None] * design) + np.diag([1, 1, 0]), design.T @ (w * y)
        )
        np.testing.assert_allclose(x @ x.T @ a + b, design @ ref)
        a2, b2 = coefficients(x[1:] @ x[1:].T, y[1:], np.ones(3))
        np.testing.assert_allclose(x @ x[1:].T @ a2 + b2, design @ ref)

    def test_equal_seed_weight(self):
        a = {m: 0.25 for m in METHODS}
        b = {m: 0.75 for m in METHODS}
        result = boot([{"x": a, "y": a}, {"x": b}])
        self.assertEqual(result["n_unique"], 2)
        self.assertEqual(result["probe"], 0.5)
        self.assertEqual(result["gain_hi"], 0)
