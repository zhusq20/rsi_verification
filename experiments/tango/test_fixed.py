import json
import unittest

from fixed_analysis import paired, signals
from fixed_design import ARMS, intervene, key
from fixed_judge import build_request, metrics


class FrozenTest(unittest.TestCase):
    def test_blind_and_distinct(self):
        message = build_request("question", "42")
        self.assertEqual(len(message), 2)
        self.assertEqual(
            json.loads(message[1]["content"]),
            dict(problem="question", proposed_answer="42"),
        )
        self.assertNotEqual(key("1", "2"), key("1", "02"))
        self.assertNotEqual(key("1", "2"), key("12", ""))

    def test_noise_never_edits_uncertain_or_already_wrong_calls(self):
        for arm in ARMS:
            for truth, raw in [
                (True, None),
                (False, None),
                (True, False),
                (False, True),
                (None, None),
            ]:
                for i in range(128):
                    r = intervene(arm, 1, i, truth, raw)
                    self.assertFalse(r["flipped"])
                    self.assertIsNone(r["eligible"])
                    self.assertIs(r["reward"], raw)

    def test_only_one_direction_with_paired_draws(self):
        for y in (False, True):
            for i in range(128):
                interventions = {a: intervene(a, 1, i, y, y) for a in ARMS}
                self.assertEqual(len({r["draw"] for r in interventions.values()}), 1)
                self.assertIs(interventions["baseline"]["reward"], y)
                affected = "fn" if y else "fp"
                other = "fp" if y else "fn"
                for dose in ["5", "10"]:
                    self.assertIs(interventions[other + dose]["reward"], y)
                    r = interventions[affected + dose]
                    self.assertIs(r["reward"], y ^ (r["draw"] < int(dose) / 100))
                if interventions[affected + "5"]["flipped"]:
                    self.assertTrue(interventions[affected + "10"]["flipped"])

    def test_coverage_and_confusion(self):
        rows = [
            dict(truth=y, raw=v, status="complete")
            for y in (True, False)
            for v in (True, False, None)
        ]
        rows.append(dict(truth=None, raw=None, status="length"))
        m = metrics(rows, "raw")
        for k in ["tp", "tn", "fp", "fn", "missing_wrong", "missing_right", "length"]:
            self.assertEqual(m[k], 1)
        self.assertEqual(m["fpr"], 0.5)
        self.assertEqual(m["fnr"], 0.5)
        self.assertIsNone(metrics(rows[-1:], "raw")["fpr"])

    def test_mixed_groups_include_solver_failures_and_mask_judge_abstentions(self):
        ok = dict(
            status="complete",
            raw=True,
            reward=True,
            flipped=False,
            reviewed=True,
            key="same",
        )
        fn = dict(ok, reward=False, flipped=True)
        unknown = dict(ok, raw=None, reward=None)
        truncated = dict(
            ok, raw=None, status="length", reward=False, reviewed=None, key=None
        )
        stats = signals(
            [
                ok,
                ok,
                fn,
                ok,
                fn,
                unknown,
                truncated,
                truncated,
                ok,
                unknown,
                unknown,
                unknown,
            ]
        )
        self.assertEqual(stats["gained_groups"], 1)
        self.assertEqual(stats["lost_groups"], 1)
        self.assertEqual(stats["used"], 7)
        self.assertEqual(stats["active"], 4)
        self.assertEqual(stats["flips_used"], 2)
        self.assertEqual(stats["split_identical_answer"], 1)
        self.assertEqual(stats["gained_all_correct"], 1)

    def test_pair_differences(self):
        a = paired([1, 1, 0, 0], [1, 0, 0, 0])
        self.assertEqual((a["wins"], a["losses"], a["delta_pp"]), (1, 0, 25))
        b = paired([0, 1], [0, 1])
        self.assertEqual((b["low_pp"], b["high_pp"], b["p_exact"]), (0.0, 0.0, 1.0))


if __name__ == "__main__":
    unittest.main()
