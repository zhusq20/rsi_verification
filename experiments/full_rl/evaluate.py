"""Ordinary held-out evaluation. Keep the two confirmation sets sealed."""

import json
import os
import sys

import torch
from rollout import OUT, Policy, read, write
from score import score


def evaluate(task, seed, arm, step, rank):
    folder = OUT / task / f"seed-{seed}" / arm
    dest = folder / f"eval-{step}"
    dest.mkdir(parents=True, exist_ok=True)
    qs = read(OUT / f"{task}_eval.jsonl")[rank::4]
    policy = Policy(64, 6144)
    if step:
        state = torch.load(
            folder / f"model-{step}.pt",
            map_location="cpu",
            weights_only=True,
            mmap=True,
        )
        policy.model.load_state_dict(state, strict=True)
        del state
    results = []
    for a in range(0, len(qs), 64):
        chunk = qs[a : a + 64]
        f = dest / f"part-{rank}-{a}.jsonl"
        if not f.exists():
            rows = policy.generate(chunk, 1, 0, limit=4096, greedy=True)
            score(chunk, rows, int(os.environ["CUDA_VISIBLE_DEVICES"]))
            write(f, rows)
        rows = read(f)
        assert [r["id"] for r in rows] == [q["id"] for q in chunk]
        results += rows
    summary = dict(
        n=len(qs),
        strict=sum(r["T"] for r in results),
        extra=sum(r["W"] and not r["T"] for r in results),
        invalid=sum(not r["valid"] for r in results),
        unjudged=sum(r["judge"] == "NA" for r in results),
    )
    (dest / f"rank-{rank}.json").write_text(json.dumps(summary))


if __name__ == "__main__":
    task, seed, arm, step, rank = sys.argv[1:]
    evaluate(task, seed, arm, int(step), int(rank))
