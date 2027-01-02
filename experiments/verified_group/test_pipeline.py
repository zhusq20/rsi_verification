"""Run with the verified_group environment, CPU only. No real checkpoints written."""

import contextlib
import io
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import torch
import analyze
import online
import study
from experiments.hidden_confirm.test_pipeline import policy, loss, sample, verifier
from decide import decide


class Pipeline(unittest.TestCase):
    def test_decision_replay(self):
        import random

        for step in range(1, 80):
            rng = random.Random(step)
            bits = [[rng.random() < 0.93 for _ in range(8)] for _ in range(128)]
            group, pair = [
                decide(arm, 42, step, lambda i, j: bits[i][j]) for arm in study.ARMS
            ]
            self.assertEqual(group["trail"], pair["trail"])
            self.assertEqual(group["groups"], pair["groups"])
            self.assertEqual(sum(v != 0 for v in pair["adv"]), 2 * pair["groups"])
            self.assertGreaterEqual(
                sum(v != 0 for v in group["adv"]), 2 * group["groups"]
            )

    def test_recover(self):
        fake = dict(
            sample=SimpleNamespace(sample=sample),
            slime_hidden=SimpleNamespace(policy_loss=loss),
            rollout=SimpleNamespace(prompt=lambda tok, q: [0]),
        )
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.dict(sys.modules, fake),
            patch.multiple(online, FIRST=20, LAST=21, service=verifier),
            contextlib.redirect_stdout(io.StringIO()),
        ):
            for arm in study.ARMS:
                root = Path(tmp) / arm
                root.mkdir()
                state = root / "state.pt"
                save = torch.save

                def interrupt(obj, path):
                    if path.name == "model.tmp":
                        raise InterruptedError
                    save(obj, path)

                first = policy()
                with (
                    patch.object(torch, "save", interrupt),
                    self.assertRaises(InterruptedError),
                ):
                    online.train(first, 42, arm, root, state, "toy")
                self.assertTrue(state.exists())
                restored = policy()
                online.train(restored, 42, arm, root, state, "toy")
                self.assertTrue(
                    torch.equal(first.model.emb.weight, restored.model.emb.weight)
                )
                self.assertFalse(
                    torch.equal(first.model.emb.weight, policy().model.emb.weight)
                )
                for step in (20, 21):
                    analyze.check_batch(
                        study.read(root / f"batch-{step}.json"),
                        study.read(root / f"step-{step}.json"),
                    )

    def test_aggregate(self):
        records = {}
        for s in study.SEEDS:
            for a in study.REFERENCES:
                records[s, a] = study.read(study.ref(s, a) / "result.json")
            records[s, "group8"] = records[s, "confirm4"]
            records[s, "pair8"] = records[s, "rotate"]
        diff = analyze.comparisons(records, list(study.file("eval-prompts.json")))
        self.assertEqual(diff["pair8 - rotate"]["mean"], [0, 0, 0])
        self.assertEqual(
            diff["group8 - rotate"],
            study.read(study.parent.RUN / "paired.json")["difference"]["rotate"],
        )
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(analyze, "RUN", Path(tmp)),
            patch.object(analyze, "collect", return_value=records),
        ):
            analyze.report()
            self.assertTrue((Path(tmp) / "RESULTS_zh.md").is_file())

    def test_release_draws(self):
        plan = study.verify()
        for s in study.SEEDS:
            first = [
                study.read(study.RUN / str(s) / a / "batch-1.json") for a in study.ARMS
            ]
            for d in first:
                self.assertEqual(d["plan"], study.sha(study.PLAN))
                self.assertEqual(d["decision"]["calls"], 128)
            self.assertEqual(
                first[0]["decision"]["trail"], first[1]["decision"]["trail"]
            )
            self.assertEqual(
                online.strip(first[0]["rows"]), online.strip(first[1]["rows"])
            )
            self.assertEqual(
                plan["first_batches"][str(s)],
                study.sha(study.ref(s, "rotate") / "batch-1.json"),
            )


if __name__ == "__main__":
    unittest.main()
