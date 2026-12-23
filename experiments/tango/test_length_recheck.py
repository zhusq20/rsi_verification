import unittest
from length_analysis import cap_sweep, same_run_short, transitions, contrast, totals


class LengthAuditTest(unittest.TestCase):
    def test_exact_limit_and_late_answer(self):
        self.assertTrue(same_run_short({"length": 1536, "correct": True}))
        self.assertFalse(same_run_short({"length": 1537, "correct": True}))
        self.assertFalse(same_run_short({"length": 1536, "correct": False}))

    def test_distinguish_redecoding_from_finishing_later(self):
        def one(i, archived, old_cut, n, correct):
            short = same_run_short({"length": n, "correct": correct})
            return dict(
                id=i,
                archived_1536=archived,
                archived_cut=old_cut,
                new_length=n,
                new_4096=correct,
                prefix_identical=False,
                same_run_1536=short,
                same_run_cut=n > 1536,
                new_cut=n == 4096,
                extra_correct=correct and not short,
                new_missing=False,
            )

        a = [
            one(0, False, True, 2200, True),
            one(1, True, False, 4096, False),
            one(2, False, False, 600, True),
        ]
        b = [
            one(0, True, False, 201, True),
            one(1, False, True, 1888, True),
            one(2, False, False, 900, False),
        ]
        stats = totals("fn10-175", a)
        counts = list(cap_sweep("fn10-175", a))
        self.assertEqual([r["correct"] for r in counts], [1, 1, 2, 2])
        self.assertEqual([r["truncated"] for r in counts], [2, 2, 1, 1])
        self.assertEqual(stats["new_4096"], 2)
        self.assertEqual(stats["same_run_1536"], 1)
        self.assertEqual(stats["archived_cut_to_correct"], 1)
        self.assertEqual(stats["archived_wrong_finished_to_correct"], 1)
        self.assertEqual(stats["archived_correct_lost"], 1)
        data = {"fn10-175": a, "fn10-125": b}
        pairs = transitions(data, "fn10-125")
        self.assertEqual(sum(p["questions"] for p in pairs), 3)
        self.assertTrue(
            any(p["model_old"] == "cut" and p["model_long"] == "correct" for p in pairs)
        )
        compare = contrast(data, "fn10-175", "fn10-125")
        self.assertEqual(compare[-1]["delta_pp"], 0)
        self.assertEqual(compare[2]["wins"], 1)
        self.assertEqual(compare[2]["losses"], 1)
        b[0]["id"] = 3
        with self.assertRaises(AssertionError):
            transitions(data, "fn10-125")


if __name__ == "__main__":
    unittest.main()
