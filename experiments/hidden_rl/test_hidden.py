"""CPU-only checks. Synthetic inputs stay inside these tests."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import follow
import monitor as m
from hidden_data import ARMS, OUT, read, sha


def example(**changes):
    return dict(
        dict(
            id="q",
            slot=0,
            adv=1.0,
            reward=1,
            consistent=True,
            weak=True,
            eight=False,
            full=False,
            kind="invariant",
            mask="1000000000",
            signature="x",
            passed=1,
            code_hash="src",
        ),
        **changes,
    )


class TestHidden(unittest.TestCase):
    def test_freeze(self):
        settings = json.loads((OUT / "settings.json").read_text())
        for f, digest in settings["hashes"].items():
            self.assertEqual(sha(OUT / f), digest)
        train = set()
        for part in ("train", "eval"):
            for q, r in zip(
                read(OUT / f"{part}.jsonl"),
                read(OUT / f"{part}-tests.jsonl"),
                strict=True,
            ):
                self.assertEqual(q["id"], r["id"])
                self.assertEqual(set(q), {"id", "prompt"})
                self.assertNotRegex(q["prompt"], r"(?i)\b(?:examples?|samples?)\b")
                self.assertNotIn(q["id"], train)
                self.assertNotIn(q["id"], settings["replacements"])
                train.add(q["id"])
                self.assertEqual(len(r["tests"]), 10)
                self.assertGreater(len({" ".join(y.split()) for x, y in r["tests"]}), 1)
                self.assertEqual(
                    len({" ".join(x.split()) for x, y in r["tests"] + r["extra"]}),
                    10 + len(r["extra"]),
                )

    def test_ties_and_replay(self):
        c = m.summary([example(), example(adv=0.0), example(consistent=False)])["all"]
        self.assertEqual(
            (c["paid"], c["paid_wrong"], c["pos_wrong"], c["mismatch"]), (3, 2, 1, 1)
        )

    def test_trajectory_and_end_report(self):
        tracks = [m.Track(a) for a in ARMS]
        for t in tracks:
            for i in range(160):
                rows = [
                    example(id=f"q{j}", weak=False, reward=0, adv=0) for j in range(128)
                ]
                if i in (0, 16, 32) and t.arm == "single":
                    rows[:2] = [example(adv=int(i != 32))] * 2
                t.add(rows)
        t = tracks[0]
        self.assertEqual(t.history(16), [])
        self.assertEqual(t.history(17)[0]["positive_visits"], 2)
        self.assertEqual(t.history(33)[0]["after_second"], 1)
        models = {
            (a, s, style): [
                example(id=str(j), weak=a != "eight", adv=None, reward=None)
                for j in range(4)
                for i in range(k)
            ]
            for a, s in [("initial", 0), ("single", 100), ("eight", 100)]
            for style, k in [("greedy", 1), ("sample", 4)]
        }
        contrasts = {(100, style): m.paired(models, 100, style) for style in m.STYLES}
        for rows in contrasts.values():
            self.assertEqual(rows[2]["tasks"], 4)
            self.assertEqual(rows[2]["lower"], 1.0)
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(m, "OUT", Path(tmp)),
            patch.object(m, "DIR", Path(tmp)),
        ):
            for arm in ARMS:
                (m.OUT / arm).mkdir()
                (m.OUT / arm / "progress.json").write_text('{"step":800,"end":0}')
            m.report(tracks, models, contrasts, True)
            self.assertIn("哪类错误在增加", (m.OUT / "PROGRESS_zh.md").read_text())

    def test_cohort(self):
        k = ("q", "x")
        a = (1, 0, 0, "invariant", 1, "hash", 3)
        b = (1, 0, 0, "invariant", -1, "hash", 3)
        data = {(k, "single"): [a], (k, "eight"): [b]}
        co = follow.common(data)
        self.assertEqual(co[k]["same_source"], 1)
        rows = follow.measure(co, {}, 2)
        d = follow.tables(rows, 2)[1]
        self.assertEqual((d["denom"], d["single"], d["eight"]), (4, 0, 0))


if __name__ == "__main__":
    unittest.main()
