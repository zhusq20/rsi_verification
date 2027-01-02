"""Run with env.sh sourced, without a GPU or training writes."""

import random
import unittest
from unittest.mock import patch
from pathlib import Path
from tempfile import TemporaryDirectory

from study import ARMS, FIRST, MAX_CHECKS, SEEDS, write
import analyze
from decide import decide


class P0(unittest.TestCase):
    def test_deterministic_replay(self):
        for seed in SEEDS:
            for step in range(FIRST, FIRST + 10):
                rng = random.Random(seed + step)
                labels = [[rng.random() < 0.85 for _ in range(8)] for _ in range(128)]
                outputs = {}
                for arm in ARMS:
                    seen = set()

                    def query(i, j):
                        self.assertNotIn((i, j), seen)
                        self.assertTrue(0 <= j < 8)
                        seen.add((i, j))
                        return labels[i][j]

                    d = decide(arm, seed, step, query)
                    self.assertEqual(len(seen), MAX_CHECKS)
                    outputs[arm] = d
                    a = d.pop("adv")
                    d["status"] = "".join("1" if x else "0" for _, _, x in d["trail"])
                    record = dict(seed=seed, step=step, arm=arm, plan="test")
                    data = dict(
                        **record, rows=[dict(adv=x, valid=True) for x in a], decision=d
                    )
                    record.update(
                        positive=d["groups"],
                        groups=d["groups"],
                        calls=512,
                        update=dict(active=2 * d["groups"]),
                    )
                    analyze.check_batch(data, record)
                h, thinned, u = [outputs[k] for k in ARMS]
                self.assertEqual(h["groups"] - u["groups"], h["chosen_recovered"])
                self.assertEqual(u["chosen_recovered"], 0)
                self.assertEqual(thinned["groups"], h["shadow"]["D"])
                self.assertEqual(h["trail"], thinned["trail"])
                self.assertEqual(h["trail"], u["trail"])

    def test_unanimous(self):
        for ok in (True, False):
            for arm in ARMS:
                d = decide(arm, 42, FIRST, lambda i, j: ok)
                self.assertEqual(d["groups"], 0)
                self.assertEqual(d["calls"], 512)

    def test_summary_in_tempdir(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            ids = [str(i) for i in range(93)]
            plan = root / "test-plan"
            plan.write_text("test")
            for seed in SEEDS:
                for arm in ARMS:
                    target = root / str(seed) / arm
                    target.mkdir(parents=True)
                    rate = {"H": 0.5, "L": 0.25, "U": 0.375}[arm]
                    write(
                        target / "result.json",
                        dict(
                            plan=analyze.sha(plan),
                            analysis_sha=analyze.sha(Path(analyze.__file__)),
                            dev=dict(
                                pass1=rate,
                                by_question=dict.fromkeys(ids, rate),
                                truncated=0,
                                generated=1488,
                            ),
                            train=dict(
                                groups=1,
                                selected_extra=0,
                                covered=1,
                                updates=1,
                                wrong_per_positive=0,
                                wrong_per_generation=0,
                                truncated=0,
                                generated=128,
                                calls=512,
                            ),
                        ),
                    )
            with patch.multiple(analyze, RUN=root, PLAN=plan, file=lambda name: ids):
                analyze.report()
            text = (root / "RESULTS_zh.md").read_text()
            self.assertIn("+25.00", text)
            self.assertIn("+12.50", text)
