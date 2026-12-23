import json
import unittest
from collections import defaultdict

from calibration_blind import entries
from calibration_score import confusion, stability
from local_judge import make_messages


class CalibrationTest(unittest.TestCase):
    def test_labels_cannot_change_requests(self):
        data = [
            dict(
                id=str(i),
                prompt="Test problem",
                label="Private label",
                response="Solver's complete solution",
                final=str(i),
                status="completed",
            )
            for i in range(260)
        ]
        data[1]["status"] = "truncated"
        data[2]["final"] = None
        jobs = entries(data)
        self.assertEqual(jobs, entries([dict(r, label="Changed") for r in data]))
        seen = defaultdict(list)
        for worker, shard in enumerate(jobs):
            for r in shard:
                k = r["id"].split(":")[0]
                seen[k].append(worker)
                messages = make_messages(r["messages"], "verify", {})
                self.assertEqual(
                    json.loads(messages[1]["content"]),
                    {"problem": "Test problem", "proposed_answer": k},
                )
        self.assertNotIn("1", seen)
        self.assertNotIn("2", seen)
        self.assertEqual(len(seen), 258)
        self.assertEqual(sum(len(set(v)) == 3 for v in seen.values()), 256)

    def test_count_abstentions_by_truth(self):
        rows = [
            dict(truth=y, votes=[v]) for y in [False, True] for v in ["YES", "NO", None]
        ]
        c = confusion(rows)
        self.assertEqual(c["coverage"]["rate"], 2 / 3)
        self.assertEqual(c["fpr_among_decisions"]["rate"], 0.5)
        self.assertEqual(c["fnr_among_decisions"]["rate"], 0.5)
        self.assertEqual(c["fp_per_wrong"]["rate"], 1 / 3)
        self.assertEqual(c["fnr_if_unjudged_rejected"]["rate"], 2 / 3)
        self.assertIsNone(confusion([])["fp_per_wrong"]["rate"])

    def test_instability_and_repeated_errors_are_distinct(self):
        rows = [
            dict(truth=True, votes=v)
            for v in (
                ["YES", "NO", "YES"],
                ["NO"] * 3,
                [None] * 3,
                [None, "YES", "YES"],
                ["YES"],
            )
        ]
        m = stability(rows)
        self.assertEqual(m["n"], 4)
        self.assertEqual(m["complete"], 2)
        self.assertEqual(m["always_wrong"], 1)
        self.assertEqual(m["any_status_changed"]["count"], 2)
        self.assertEqual(m["yes_no_flips_complete"]["count"], 1)
        self.assertEqual(m["all_missing"], 1)
        self.assertEqual(confusion(rows)["fn"], 1)


if __name__ == "__main__":
    unittest.main()
