"""Persistent class-conditional flips in the R-Zero solver only."""

import json
import os
from pathlib import Path

import numpy as np

ARMS = ("Baseline", "FP-10", "FN-10")
SEED = 20261213
BATCH = 512 * 5


def decisions(arm, generation, step, original):
    if arm not in ARMS or generation not in (1, 2, 3) or not 1 <= step <= 15:
        raise ValueError((arm, generation, step))
    if original.shape != (BATCH,) or not np.isin(original, (0, 1)).all():
        raise ValueError("Expected a full binary batch")
    # Draw by prompt occurrence and completion number BEFORE load balancing.
    # The same random numbers are paired across arms, independent of generation RNG.
    draw = np.random.default_rng([SEED, generation, step]).random(BATCH) < 0.10
    if arm == "FP-10":
        return np.maximum(original, draw)
    if arm == "FN-10":
        return np.minimum(original, ~draw)
    return original.copy()


def stats(original, actual, fmt):
    def flat_groups(bits):
        score = (9 * bits + fmt).reshape(-1, 5)
        return int((score.min(axis=1) == score.max(axis=1)).sum())

    return dict(
        responses=len(original),
        rejected=int((original == 0).sum()),
        accepted=int((original == 1).sum()),
        fp=int((actual > original).sum()),
        fn=int((actual < original).sum()),
        flat_before=flat_groups(original),
        flat_after=flat_groups(actual),
    )


def apply(name, step, order, batch, rewards, metrics):
    """Mutate the terminal score immediately before GRPO advantage calculation."""
    import torch

    root = Path(os.environ["ARCHIVE"])
    arm = os.environ["RZERO_ARM"]
    assert root.name == arm and name in ("s1", "s2", "s3")
    generation = int(name[1])
    assert np.array_equal(np.sort(order), np.arange(BATCH))
    inverse = np.argsort(order)
    uids = batch.non_tensor_batch["uid"][inverse].reshape(-1, 5)
    assert (uids == uids[:, :1]).all() and len(set(uids[:, 0])) == 512
    original = np.asarray(metrics["accuracy"])[inverse]
    fmt = np.asarray(metrics["format"])[inverse]
    assert np.isin(fmt, (0, 1)).all()
    actual = decisions(arm, generation, step, original)
    old_scores = (0.9 * original + 0.1 * fmt)[order]
    new_scores = (0.9 * actual + 0.1 * fmt)[order]
    last = batch.batch["response_mask"].sum(-1).long() - 1
    rows = torch.arange(BATCH)
    assert torch.equal(rewards[rows, last], rewards.new_tensor(old_scores))
    rewards[rows, last] = rewards.new_tensor(new_scores)
    assert torch.equal(rewards.sum(-1), rewards.new_tensor(new_scores))
    metrics["original_accuracy"] = metrics["accuracy"]
    metrics["accuracy"] = actual[order].tolist()
    metrics["overall"] = new_scores.tolist()
    metrics["added_fp"] = (actual > original).astype(float).tolist()
    metrics["added_fn"] = (actual < original).astype(float).tolist()

    record = dict(
        arm=arm,
        generation=generation,
        step=step,
        seed=SEED,
        original=original.astype(int).tolist(),
        actual=actual.astype(int).tolist(),
        format=fmt.astype(int).tolist(),
        **stats(original, actual, fmt),
    )
    path = root / "noise" / f"{name}-{step:02}.json"
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(record) + "\n")
    temp.replace(path)


def audit_round(root, generation):
    """Recompute every flip and count the two distinct denominators."""
    root = Path(root)
    totals = {}
    for step in range(1, 16):
        record = json.loads(
            (root / "noise" / f"s{generation}-{step:02}.json").read_text()
        )
        assert (
            record["generation"],
            record["step"],
            record["seed"],
            record["arm"],
        ) == (generation, step, SEED, root.name)
        original = np.array(record["original"])
        fmt = np.array(record["format"])
        actual = decisions(root.name, generation, step, original)
        assert np.array_equal(record["actual"], actual)
        for key, value in stats(original, actual, fmt).items():
            assert record[key] == value
            totals[key] = totals.get(key, 0) + value
    for k, denom in (("fp", "rejected"), ("fn", "accepted")):
        totals[k + "r"] = totals[k] / totals[denom] if totals[denom] else None
    return totals
