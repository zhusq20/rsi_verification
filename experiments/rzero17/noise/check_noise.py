"""Exercise the actual batch reward manager and the solver hook with a CPU fixture."""

import os
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np
import torch
from reward_noise import ARMS, BATCH, SEED, apply, audit_round
from verl.workers.reward import BatchFunctionRewardManager
from verl.workers.reward.config import RewardConfig


class Fixture(SimpleNamespace):
    def __len__(self):
        return len(self.batch["responses"])


def check(folder):
    samples = [
        r"\boxed{1}",
        r"\boxed{2}",
        r"<think>x</think>\boxed{1}",
        r"<think>x</think>\boxed{2}",
        "missing",
    ]
    config = RewardConfig(
        reward_function="./examples/reward_function/math.py:compute_score"
    )
    config.post_init()
    tokenizer = SimpleNamespace(decode=lambda ids, **kw: samples[int(ids[0])])
    manager = BatchFunctionRewardManager(config, tokenizer)
    order = np.random.default_rng(42).permutation(BATCH)
    batch = Fixture(
        batch={
            "responses": torch.tensor(order % 5)[:, None].repeat(1, 2),
            "response_mask": torch.tensor(
                np.stack((np.ones(BATCH), order % 2), axis=1)
            ).long(),
        },
        non_tensor_batch={
            "uid": (order // 5).astype(str),
            "ground_truth": ["1"] * BATCH,
        },
    )
    original, metrics = manager.compute_reward(batch)
    expected = np.tile([1, 0, 1, 0, 0], 512)
    fmt = np.tile([0, 0, 1, 1, 0], 512)
    assert np.array_equal(metrics["accuracy"], expected[order])
    assert np.array_equal(metrics["format"], fmt[order])
    for arm in ARMS:
        path = Path(folder) / arm
        (path / "noise").mkdir(parents=True)
        os.environ.update(RZERO_ARM=arm, ARCHIVE=str(path))
        for g in (1, 2, 3):
            for step in range(1, 16):
                rewards = original.clone()
                scores = metrics.copy()
                apply(f"s{g}", step, order, batch, rewards, scores)
                bits = expected.copy()
                if arm != "Baseline":
                    draws = np.random.default_rng([SEED, g, step]).random((512, 5))
                    bits[draws.ravel() < 0.10] = int(arm == "FP-10")
                else:
                    assert torch.equal(rewards, original)
                assert np.array_equal(scores["accuracy"], bits[order])
                assert np.array_equal(scores["format"], fmt[order])
                assert torch.equal(
                    rewards.sum(1),
                    torch.tensor((0.9 * bits + 0.1 * fmt)[order]).float(),
                )
            totals = audit_round(path, g)
            print(arm, g, totals)
            assert (totals["fp"] > 0) == (arm == "FP-10")
            assert (totals["fn"] > 0) == (arm == "FN-10")


if __name__ == "__main__":
    with TemporaryDirectory() as folder:
        check(folder)
