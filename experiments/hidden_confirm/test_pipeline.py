"""In-memory toy gradient and interrupted-run tests. No model, GPUs or held-out tests."""

import contextlib
import io
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch
from torch import nn

import analyze
import online
from decide import decide
from study import read


class Toy(nn.Module):
    def __init__(self):
        super().__init__()
        self.emb = nn.Embedding(8, 8)

    def forward(self, input_ids, use_cache, logits_to_keep):
        return SimpleNamespace(logits=self.emb(input_ids)[:, -logits_to_keep:])


def policy():
    torch.manual_seed(123)
    return SimpleNamespace(model=Toy(), n=64, tok=None, sync=lambda: None)


def loss(logits, targets, adv):
    return nn.functional.cross_entropy(logits, targets) * adv


def sample(policy, qs, count, start):
    return [
        dict(
            id=q["id"],
            slot=i,
            seed=start + g * count + i,
            stopped=True,
            tokens=[1 + i % 4],
            response=str(i),
        )
        for g, q in enumerate(qs)
        for i in range(count)
    ]


@contextlib.contextmanager
def verifier(mode):
    assert mode == "paid"

    def query(req):
        d = decide(
            req["arm"], req["seed"], req["step"], lambda i, j: i % 4 < 2, req["target"]
        )
        return dict(
            **d,
            valid=[True] * 128,
            status="".join("1" if ok else "0" for _, _, ok in d["trail"]),
        )

    yield query


class Pipeline(unittest.TestCase):
    def test_recovery(self):
        fake = dict(
            sample=SimpleNamespace(sample=sample),
            slime_hidden=SimpleNamespace(policy_loss=loss),
            rollout=SimpleNamespace(prompt=lambda tok, q: [0]),
        )
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.dict(sys.modules, fake),
            patch.multiple(
                online, FIRST=420, LAST=421, service=verifier, CACHE=Path(tmp) / "cache"
            ),
            contextlib.redirect_stdout(io.StringIO()),
        ):
            root = Path(tmp) / "confirm4"
            online.CACHE.mkdir()
            root.mkdir()
            state = root / "state.pt"
            # Simulate an interruption just before writing the final model.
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
                online.train(first, 42, "confirm4", root, state, "test")
            self.assertTrue(state.exists())
            restored = policy()
            online.train(restored, 42, "confirm4", root, state, "test")
            self.assertFalse(state.exists())
            self.assertTrue(
                torch.equal(first.model.emb.weight, restored.model.emb.weight)
            )
            self.assertFalse(
                torch.equal(first.model.emb.weight, policy().model.emb.weight)
            )
            for arm in ("matched", "rotate", "sequential4"):
                folder = root.parent / arm
                folder.mkdir()
                online.train(policy(), 42, arm, folder, folder / "state.pt", "test")
                for step in (420, 421):
                    analyze.check_batch(
                        read(folder / f"batch-{step}.json"),
                        read(folder / f"step-{step}.json"),
                    )
            self.assertEqual(
                read(root / "trained.json")["counts"],
                read(root.parent / "matched/trained.json")["counts"],
            )

    def test_paired_question_bootstrap(self):
        result = analyze.paired(np.vstack([np.eye(1, 93), -np.eye(1, 93)]))
        self.assertEqual(result["mean"], [0, 0, 0])
        self.assertGreater(result["42"][0], 0)
        self.assertLess(result["137"][0], 0)


if __name__ == "__main__":
    unittest.main()
