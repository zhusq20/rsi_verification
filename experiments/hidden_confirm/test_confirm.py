import json
import random
import unittest

from decide import decide, permutations
from online import service, strip
from study import ARMS, P2, file, verify


class Selection(unittest.TestCase):
    def test_random(self):
        for step in range(401, 501):
            rng = random.Random(step)
            masks = [[rng.random() < 0.75 for _ in range(8)] for _ in range(128)]
            for arm in ARMS:
                target = 3 if arm == "matched" else None
                d = decide(arm, 42, step, lambda i, j: masks[i][j], target)
                self.assertLessEqual(d["calls"], 128)
                self.assertEqual(len(set((i, j) for i, j, _ in d["trail"])), d["calls"])
                self.assertEqual(
                    sum(a != 0 for a in d["adv"]),
                    d["groups"] * (4 if arm == "rotate" else 2),
                )
                if arm == "matched":
                    self.assertEqual(d["groups"] + d["deficit"], target)
                if arm == "confirm4":
                    order, tests, _ = permutations(42, step)
                    self.assertEqual(
                        [x[:2] for x in d["trail"][:96]],
                        [
                            [4 * g + i, tests[g][0] + 1]
                            for g in range(32)
                            for i in order[g][:3]
                        ],
                    )

    def test_ties(self):
        for arm in ARMS:
            for ok in (False, True):
                d = decide(
                    arm, 137, 450, lambda i, j: ok, 3 if arm == "matched" else None
                )
                self.assertEqual(d["groups"], 0)
                self.assertFalse(any(d["adv"]))

    def test_last_incomplete(self):
        order, _, _ = permutations(42, 401)
        d = decide("confirm4", 42, 401, lambda i, j: i % 4 != order[i // 4][0])
        self.assertEqual((d["calls"], d["groups"]), (128, 10))


def smoke():
    verify()
    rows = [
        json.loads(line)
        for rank in (0, 1)
        for line in (P2 / f"42/p2/trunk/paid-400-{rank}.jsonl").read_text().splitlines()
    ]
    assert len(rows) == 128
    assert [r["id"] for r in rows[::4]] == file("order-42.json")[399 * 32 : 400 * 32]
    assert all(len(t) == 8 for t in file("paid.json").values())
    target = None
    with service("paid") as judge:
        for arm in ARMS:
            req = dict(
                seed=42,
                step=400,
                arm=arm,
                target=target if arm == "matched" else None,
                rows=strip(rows),
            )
            d = judge(req)
            if arm == "confirm4":
                target = d["groups"]
            if arm == "matched":
                assert d["groups"] == target
            assert all(
                (s == "1") == ok and 1 <= j <= 8
                for s, (i, j, ok) in zip(d["status"], d["trail"], strict=True)
            )
            assert all(
                valid == r["valid"] for valid, r in zip(d["valid"], rows, strict=True)
            )
            print(arm, d["calls"], d["groups"], sum(a > 0 for a in d["adv"]))
        bad = [dict(r, stopped=False) for r in strip(rows)]
        d = judge(dict(seed=42, step=400, arm="confirm4", target=None, rows=bad))
        assert d["status"] == "I" * 128 and not any(d["adv"])
    print("isolated paid verifier smoke passed")


if __name__ == "__main__":
    smoke()
