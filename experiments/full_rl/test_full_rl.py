import unittest
import random
from plan import BATCH, EVAL_STEPS, FORMATION_STEPS, POOL, SEED, assign, training_order
from score import brief_verdict, final, strict
from schedule import jobs


class Checks(unittest.TestCase):
    def test_paired(self):
        for a in ("T", "W", "R", "P", "A", "B", "C", "D"):
            rows = [
                dict(id="1", T=t, W=w, valid=True)
                for t, w in [(0, 1), (0, 0), (1, 1), (1, 1)]
            ]
            assign(rows, a, 42, 1, 1)
            self.assertEqual(sum(r["reward"] for r in rows), 3 if a in "WRPB" else 2)
            self.assertTrue(all(r["reward"] for r in rows[2:]))
            self.assertAlmostEqual(sum(r["adv"] for r in rows), 0)

    def test_all_wrong(self):
        rows = [dict(id="a", T=False, W=i == 0, valid=i != 3) for i in range(4)]
        assign(rows, "W", 42, 1)
        self.assertGreater(rows[0]["adv"], 0)
        assign(rows, "C", 42, 49)
        self.assertTrue(all(r["adv"] == 0 for r in rows))
        assign(rows, "R", 42, 1, 4)
        self.assertEqual([r["reward"] for r in rows], [1, 1, 1, 0])

    def test_brief_verdict(self):
        for msg in (
            "FINAL YES",
            "2+2=4. FINAL YES",
            "Line 2: FINAL YES",
            "**FINAL: YES.**",
        ):
            self.assertEqual(brief_verdict(msg), "YES")
        self.assertEqual(brief_verdict("Line 1: 2+2=4.\nLine 2: Final No."), "NO")
        for msg in (
            "YES",
            "FINAL YES or FINAL NO",
            "FINAL YES but unclear",
            "notfinal NO",
            "",
        ):
            self.assertIsNone(brief_verdict(msg))

    def test_parse(self):
        self.assertTrue(strict(final(r"$\boxed{\frac{1}{2}}$"), "0.5"))
        self.assertFalse(strict("1/51", r"\frac{1}{52}"))
        self.assertIsNone(final(r"\boxed{12}\boxed{13}"))
        self.assertEqual(final(r"\boxed{12} then \boxed{12}"), "12")
        self.assertIsNone(final(r"\boxed{12} or 13"))

    def test_long_run(self):
        pool = [{"id": i} for i in range(POOL)]
        order = training_order(pool, SEED, 1, FORMATION_STEPS)
        self.assertEqual(len(order), 12800)
        old = list(pool)
        random.Random(43).shuffle(old)
        self.assertEqual(order[:POOL], old)
        self.assertEqual(order, training_order(pool, 42, 1, 400))
        self.assertNotEqual(order[:POOL], order[POOL : 2 * POOL])
        for start in range(0, len(order), POOL):
            block = order[start : start + POOL]
            self.assertEqual(len(block), len({r["id"] for r in block}))
        self.assertEqual(len(order[8 * POOL :]), 16 * BATCH)
        self.assertEqual(EVAL_STEPS, tuple(range(50, 401, 50)))
        work = jobs()
        self.assertEqual(len(work), 74)
        self.assertEqual(
            {key for key, *_ in work if "-eval" not in key},
            {f"{task}42-{arm}" for task in ("math", "code") for arm in "WTPR"},
        )
        self.assertFalse(any("eval48" in key for key, *_ in work))

    def test_order(self):
        done = set()
        for key, dst, pre, cmd, lane in jobs():
            self.assertTrue(set(pre) <= done)
            self.assertNotIn(dst, done)
            done.add(dst)


if __name__ == "__main__":
    unittest.main()
