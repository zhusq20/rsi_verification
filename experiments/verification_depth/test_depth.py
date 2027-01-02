import random
import unittest
from experiments.hidden_confirm import analyze, decide as old
from decide import decide
from online import strip, service
from study import ARMS, SHARED, read, verify


class Selection(unittest.TestCase):
    def test_parity_and_caps(self):
        for step in range(1, 101):
            rng = random.Random(step)
            masks = [[rng.random() < 0.72 for _ in range(8)] for _ in range(128)]

            def ask(i, j):
                return masks[i][j]

            for arm in ARMS:
                d = decide(arm, 42, step, ask)
                self.assertLessEqual(d["calls"], 128)
                self.assertEqual(d["groups"], d["adv"].count(1))
                self.assertEqual(d["groups"], d["adv"].count(-1))
                if arm == "sequential4":
                    self.assertEqual(d, old.decide(arm, 42, step, ask))
                if arm == "sequential1":
                    tests = old.permutations(42, step)[1]
                    self.assertEqual(
                        d["groups"],
                        sum(
                            len({row[tests[i // 4][0]] for row in masks[i : i + 4]})
                            == 2
                            for i in range(0, 128, 4)
                        ),
                    )

    def test_ties(self):
        for arm in ARMS:
            for value in (False, True):
                d = decide(arm, 137, 80, lambda i, j: value)
                self.assertEqual((d["groups"], d["calls"]), (0, 128))


def smoke():
    verify()
    rows = read(SHARED / "42/rotate/batch-1.json")["rows"]
    with service("paid") as judge:
        for arm in ARMS:
            d = judge(dict(seed=42, step=1, arm=arm, target=None, rows=strip(rows)))
            marked = [
                dict(row, adv=a, valid=v)
                for row, a, v in zip(rows, d.pop("adv"), d.pop("valid"), strict=True)
            ]
            info = dict(seed=42, step=1, arm=arm, plan="smoke")
            analyze.check_batch(
                dict(**info, decision=d, rows=marked),
                dict(
                    **info,
                    calls=d["calls"],
                    groups=d["groups"],
                    positive=d["groups"],
                    update=dict(active=2 * d["groups"]),
                ),
            )
            print(arm, d["calls"], d["groups"], flush=True)
    with service("retest") as judge:
        masks = judge(strip(rows[:4]))
        assert len(masks) == 4 and all(len(m) == 8 for m in masks)
    with service("audit") as judge:
        assert all(len(m) == 2 for m in judge(strip(rows[:4])))
    print("Isolated verifier and scoring replay passed")


if __name__ == "__main__":
    smoke()
