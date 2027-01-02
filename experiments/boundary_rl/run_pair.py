"""Two independent GRPO policies per seed. Collect fresh samples after the final update."""

import os
import subprocess
import sys
import time
from pathlib import Path

import torch
import torch.distributed as dist

import slime_hidden
from pairs import ROOT, BATCH, LR, schedule, save, SEEDS, ARMS
from rollout import write
from train import save as atomic_save, update


def main(seed, arm):
    assert seed in SEEDS and arm in ARMS
    rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(rank)
    dist.init_process_group("nccl")
    assert dist.get_world_size() == 2
    width = BATCH // 2
    root = ROOT / str(seed) / arm
    if rank == 0:
        root.mkdir(parents=True, exist_ok=False)
    dist.barrier(device_ids=[rank])
    torch.manual_seed(seed)
    slime_hidden.SEED = seed
    data = schedule(seed)
    policy = slime_hidden.SlimePolicy(rank, 16)
    master = [torch.nn.Parameter(p.detach().float()) for p in policy.model.parameters()]
    opt = torch.optim.AdamW(master, lr=LR, weight_decay=0.0, fused=True)
    worker = subprocess.Popen(
        [os.environ["JUDGE_PY"], str(Path(__file__).with_name("worker.py")), arm],
        text=True,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
    )
    assert worker.stdout.readline().strip() == "READY"
    print("READY", rank, arm)
    for step in range(1, len(data) // BATCH + 1):
        start = time.monotonic()
        i = (step - 1) * BATCH + rank * width
        qs = data[i : i + width]
        rows, _ = policy.rollout(qs, step, rank * width, worker)
        assert [r["seed"] for r in rows] == [
            seed * 1000000 + 128 * step + rank * width * 4 + j for j in range(width * 4)
        ]
        write(root / f"paid-{step}-{rank}.jsonl", rows)
        stats = update(
            policy, qs, rows, master, opt, policy_loss=slime_hidden.policy_loss
        )
        if stats["updated"]:
            policy.sync()
        dist.barrier()
        if rank == 0:
            stats.update(
                step=step, seed=seed, arm=arm, seconds=time.monotonic() - start
            )
            save(root / f"step-{step}.json", stats)
            print(stats)
    worker.stdin.close()
    assert worker.wait(timeout=60) == 0
    if rank == 0:
        atomic_save(
            root / "model.pt", lambda f: torch.save(policy.model.state_dict(), f)
        )
        save(root / "trained.json", stats)
    dist.barrier()
    dist.destroy_process_group()
    del opt, master
    torch.cuda.empty_cache()
    from frozen import evaluate

    evaluate(policy, root, rank, seed)


if __name__ == "__main__":
    main(int(sys.argv[1]), sys.argv[2])
