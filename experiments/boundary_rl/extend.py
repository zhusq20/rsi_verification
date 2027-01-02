"""Continue the boundary pilot from saved draws, or reproduce a full trajectory."""

import json
import os
import sys
import time
import subprocess
from pathlib import Path

import torch
import torch.distributed as dist

import slime_hidden
from pairs import ROOT, SEEDS, ARMS, BATCH, LR, read, save, schedule
from rollout import write
from train import save as atomic_save, update
from frozen import evaluate


def init(seed, rank):
    torch.manual_seed(seed)
    slime_hidden.SEED = seed
    policy = slime_hidden.SlimePolicy(rank, 16)
    master = [torch.nn.Parameter(p.detach().float()) for p in policy.model.parameters()]
    opt = torch.optim.AdamW(master, lr=LR, weight_decay=0.0, fused=True)
    return policy, master, opt


def main(seed, arm):
    rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(rank)
    dist.init_process_group("nccl")
    assert seed in SEEDS and arm in ARMS and dist.get_world_size() == 2
    plan = json.loads((ROOT / "plan.json").read_text())
    assert plan["steps"] == 400 and plan["batch"] == BATCH and plan["lr"] == LR
    root = ROOT / str(seed) / arm
    old = ROOT.parent / plan["parent"] / str(seed) / arm
    local = Path("/dev/shm") / ROOT.name / f"{seed}-{arm}.pt"
    resume = os.environ.get("RESUME") == "1"
    if rank == 0:
        root.mkdir(parents=True, exist_ok=resume)
        local.parent.mkdir(exist_ok=True)
    dist.barrier(device_ids=[rank])
    data = schedule(seed, plan["epochs"])
    assert len(data) == BATCH * plan["steps"] and data[:360] == schedule(seed, 6)
    policy, master, opt = init(seed, rank)
    width = BATCH // 2

    def batch(step):
        i = (step - 1) * BATCH + rank * width
        return data[i : i + width]

    def train(qs, rows, step):
        assert [(r["id"], r["slot"], r["seed"]) for r in rows] == [
            (q["id"], j, seed * 1000000 + 128 * step + (rank * width + k) * 4 + j)
            for k, q in enumerate(qs)
            for j in range(4)
        ]
        assert all(r["reward"] == int(r["status"] == "pass") for r in rows)
        return update(
            policy, qs, rows, master, opt, policy_loss=slime_hidden.policy_loss
        )

    def restore(state):
        with torch.no_grad():
            for p, m, x in zip(
                policy.model.parameters(), master, state["master"], strict=True
            ):
                m.copy_(x)
                p.copy_(m)
        opt.load_state_dict(state["opt"])
        policy.sync()

    def checkpoint(step):
        if rank == 0:
            atomic_save(
                local,
                lambda path: torch.save(
                    dict(
                        master=[m.detach() for m in master],
                        opt=opt.state_dict(),
                        step=step,
                        seed=seed,
                        arm=arm,
                        plan=plan,
                    ),
                    path,
                ),
            )
        dist.barrier()

    def test(step):
        folder = root / str(step)
        if rank == 0:
            folder.mkdir(exist_ok=True)
            if not (folder / "trained.json").exists():
                atomic_save(
                    folder / "model.pt",
                    lambda path: torch.save(policy.model.state_dict(), path),
                )
                save(folder / "trained.json", dict(step=step, seed=seed, arm=arm))
        dist.barrier()
        evaluate(policy, folder, rank, seed)
        dist.barrier()

    if resume:
        state = torch.load(local, map_location="cpu", mmap=True, weights_only=True)
        assert state["plan"] == plan and state["arm"] == arm and state["seed"] == seed
        last = state["step"]
        restore(state)
        del state
        if last in plan["checkpoints"] and (
            last != 30 or not json.loads((root / "replay.json").read_text())["exact"]
        ):
            test(last)
    else:
        # Reconstruct Adam moments without spending any further training draws.
        for step in range(1, 31):
            rows = read(old / f"paid-{step}-{rank}.jsonl")
            stats = train(batch(step), rows, step)
            prior = json.loads((old / f"step-{step}.json").read_text())
            assert (
                stats["active"] == prior["active"]
                and stats["updated"] == prior["updated"]
            )
            if rank == 0 and step % 5 == 0:
                print("REPLAY", step)
        match = torch.ones(1, device="cuda", dtype=torch.long)
        if rank == 0:
            ref = torch.load(
                old / "model.pt", map_location="cpu", mmap=True, weights_only=True
            )
            now = policy.model.state_dict()
            assert ref.keys() == now.keys()
            different = sum(not torch.equal(t.cpu(), ref[k]) for k, t in now.items())
            del ref, now
            match.fill_(int(different == 0))
            save(
                root / "replay.json",
                dict(exact=different == 0, differing_tensors=different),
            )
            print("DIFFERENT TENSORS", different)
        dist.broadcast(match, 0)
        if match.item():
            last = 30
            policy.sync()
            checkpoint(last)
        else:
            # Refit from step 0 if the old BF16 endpoint cannot be reproduced exactly.
            base = os.environ["MODEL"]
            from safetensors.torch import load_file

            initial = {}
            for f in Path(base).glob("model*.safetensors"):
                initial.update(load_file(f))
            if "lm_head.weight" not in initial:
                initial["lm_head.weight"] = initial["model.embed_tokens.weight"]
            policy.model.load_state_dict(initial)
            del initial
            with torch.no_grad():
                for p, m in zip(policy.model.parameters(), master, strict=True):
                    m.copy_(p)
            opt.state.clear()
            policy.sync()
            last = 0
    worker = subprocess.Popen(
        [os.environ["JUDGE_PY"], str(Path(__file__).with_name("worker.py")), arm],
        text=True,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
    )
    assert worker.stdout.readline().strip() == "READY"
    for step in range(last + 1, plan["steps"] + 1):
        start = time.monotonic()
        qs = batch(step)
        rows, _ = policy.rollout(qs, step, rank * width, worker)
        write(root / f"paid-{step}-{rank}.jsonl", rows)
        stats = train(qs, rows, step)
        if stats["updated"]:
            policy.sync()
        dist.barrier()
        if rank == 0:
            stats.update(
                seed=seed,
                arm=arm,
                step=step,
                seconds=time.monotonic() - start,
                end=time.time(),
            )
            save(root / f"step-{step}.json", stats)
            save(root / "progress.json", stats)
            print(stats)
        if step % 50 == 0 or step in plan["checkpoints"]:
            checkpoint(step)
        if step in plan["checkpoints"]:
            test(step)
    worker.stdin.close()
    assert worker.wait(timeout=60) == 0
    if rank == 0:
        save(root / "complete.json", dict(seed=seed, arm=arm, step=400))
    dist.destroy_process_group()


if __name__ == "__main__":
    main(int(sys.argv[1]), sys.argv[2])
