"""Collect with one unmodified policy replica per device."""

import sys
import json
import os
from pathlib import Path
import torch
from expanded import DEST, ROOT, K, MODELS, jobs, check, dataset
from pairs import read, save, sha
from sample import sample
from rollout import write
from slime_hidden import SlimePolicy


def run(stage, gpu):
    rows = dataset()
    if stage == "trained":
        lock = json.loads((DEST / "bands.json").read_text())
        assert lock["items"] == sha(DEST / "items.json") and lock["frontier"] > 100
        s, a = MODELS[gpu // 2]
        source = ROOT / str(s) / a
        assert json.loads((source / "trained.json").read_text())["step"] == 400
        ckpt = source / "model.pt"
        if "CF_EVAL_CACHE" in os.environ:
            ckpt = Path(os.environ["CF_EVAL_CACHE"]) / f"{s}-{a}.pt"
        assert sha(ckpt) == lock["models"][f"{s}/{a}"]
    files = list(jobs(rows, stage, gpu))
    out = files[0][0].parent
    out.mkdir(parents=True, exist_ok=True)
    marker = out / f"done-{gpu}.json"
    if marker.exists():
        assert all(p.exists() for p, _, _ in files)
        return
    policy = SlimePolicy(0, 16, nccl_port=32150 + gpu)
    try:
        if stage == "trained":
            policy.model.load_state_dict(
                torch.load(ckpt, weights_only=True, map_location="cpu", mmap=True),
                strict=True,
            )
            policy.sync()
            print("LOADED", s, a, lock["models"][f"{s}/{a}"], flush=True)
        for path, batch, start in files:
            if path.exists():
                check(read(path), batch, start)
                continue
            prompts = [dict(id=q["id"], prompt=q["prompt"], examples=[]) for q in batch]
            rows = sample(policy, prompts, K, start)
            check(rows, batch, start)
            for r in rows:
                r["length"] = len(r.pop("tokens"))
            write(path, rows)
            print("SAMPLED", path.name, len(rows), flush=True)
        save(
            marker,
            dict(
                n=sum(len(b) * K for _, b, _ in files),
                stage=stage,
                items=sha(DEST / "items.json"),
            ),
        )
    finally:
        policy.engine.shutdown()


if __name__ == "__main__":
    run(sys.argv[1], int(sys.argv[2]))
