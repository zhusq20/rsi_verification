"""CPU checks for P1 panel comparison, including the pilot as a regression case."""

import unittest
from collections import defaultdict
from statistics import mean
import numpy as np

from p1_panel import PILOT, read, run_split, evaluate


def scalar(records, a, b):
    # Work directly with question IDs and raw scores, independently of indexed masks.
    step_gains = []
    same = []
    for record in records:

        def values(panel):
            keep = panel.intersection(record["evaluation"])
            return {
                label: mean(v["scores"][q][0] - v["scores"][q][1] for q in keep)
                for label, v in record["runs"].items()
            }

        x, z = values(a), values(b)
        same.extend(
            (x[k] - x["base"]) * (z[k] - z["base"]) > 0 for k in x if k != "base"
        )
        groups = defaultdict(list)
        for o in record["options"]:
            groups[o["qid"]].append(o["label"])
        effects = []
        for g in groups.values():
            high = max(x[k] for k in g)
            effects.append(
                mean(z[k] for k in g if x[k] == high) - mean(z[k] for k in g)
            )
        step_gains.append(mean(effects))
    return mean(step_gains), mean(same)


class TestPanels(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.plan = read(PILOT / "pilot.json")
        cls.data = []
        for t in cls.plan["steps"]:
            r = read(PILOT / f"step-{t}.json")
            r["runs"] = {
                k: v for k, v in r["runs"].items() if not k.startswith("repeat")
            }
            cls.data.append(r)

    def test_known_pilot(self):
        mask = np.random.default_rng(20261228).random((5000, 24)).argsort(axis=1) < 12
        result, _ = run_split(self.plan, self.data, "pilot", 24, mask, ~mask)
        self.assertAlmostEqual(result["gain"], -0.0002212171567176208)
        self.assertAlmostEqual(result["sign"], 0.38285)
        self.assertAlmostEqual(result["win"], 0.0076)

    def test_asymmetric(self):
        order = np.random.default_rng(10).random((30, 24)).argsort(axis=1)
        left = order < 7
        right = order >= 12
        d = np.array(self.plan["dev"])
        actual = [
            scalar(self.data, set(d[a]), set(d[b]))
            for a, b in zip(left, right, strict=True)
        ]
        result, _ = run_split(self.plan, self.data, "asymmetric", 7, left, right, False)
        np.testing.assert_allclose(
            [result["gain"], result["sign"]], np.mean(actual, axis=0), atol=1e-14
        )

    def test_ties(self):
        a = np.array([[[2, 2, 0], [1, 1, 1]]])
        b = np.array([[[3, 1, -1], [4, 2, 0]]])
        self.assertAlmostEqual(float(evaluate(a, b)[0]), 0.5)


if __name__ == "__main__":
    unittest.main()
