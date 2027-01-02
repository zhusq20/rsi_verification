"""Two-GPU GRPO trunk. Both branches reload the identical FP32 weights and moments."""

import datetime
import os
import subprocess
import sys
import time
from pathlib import Path

import torch
import torch.distributed as dist

import slime_hidden
from design import ROOT, LOCAL, MID, LAST, sequence, dump
from rollout import write
from train import save, update


def main(seed, switch_only=False):
    rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(rank)
    dist.init_process_group("nccl", timeout=datetime.timedelta(minutes=25))
    assert dist.get_world_size() == 2
    torch.manual_seed(seed)
    slime_hidden.SEED = seed
    data = sequence(seed)
    policy = slime_hidden.SlimePolicy(rank, 16)
    master = [torch.nn.Parameter(p.detach().float()) for p in policy.model.parameters()]
    opt = torch.optim.AdamW(master, lr=1e-6, weight_decay=0.0, fused=True)
    common = LOCAL / f"{seed}-trunk.pt"
    base = ROOT / str(seed) / "p2"
    if switch_only:
        assert (base / "trunk" / "complete.json").exists() and common.is_file()
    for arm in ("switch",) if switch_only else ("trunk", "stay", "switch"):
        folder = base / arm
        branch = arm != "trunk"
        first, last = (MID + 1, LAST) if branch else (1, MID)
        if rank == 0:
            folder.mkdir(parents=True, exist_ok=False)
        dist.barrier(device_ids=[rank])
        if branch:
            obj = torch.load(common, map_location="cpu", weights_only=True, mmap=True)
            assert obj["step"] == MID and obj["seed"] == seed and obj["arm"] == "trunk"
            with torch.no_grad():
                for p, m, t in zip(
                    policy.model.parameters(), master, obj["master"], strict=True
                ):
                    m.copy_(t)
                    p.copy_(m)
            opt.load_state_dict(obj["opt"])
            assert len(opt.state) == len(master)
            del obj
        policy.sync()
        worker = subprocess.Popen(
            [
                os.environ["JUDGE_PY"],
                str(Path(__file__).with_name("judge_channel.py")),
                str(seed),
                arm,
            ],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            text=True,
        )
        assert worker.stdout.readline().strip() == "READY"
        print("READY", seed, arm, rank, len(opt.state))
        for step in range(first, last + 1):
            t = time.time()
            pos = (step - 1) * 32 + rank * 16
            qs = data[pos : pos + 16]
            rows, _ = policy.rollout(qs, step, rank * 16, worker)
            assert len(rows) == 64 and [r["seed"] for r in rows] == list(
                range(
                    seed * 1000000 + 128 * step + rank * 64,
                    seed * 1000000 + 128 * step + rank * 64 + 64,
                )
            )
            write(folder / f"paid-{step}-{rank}.jsonl", rows)
            result = update(
                policy, qs, rows, master, opt, policy_loss=slime_hidden.policy_loss
            )
            if result["updated"]:
                policy.sync()
            counts = torch.tensor(
                [sum(r["reward"] for r in rows), sum(len(r["tokens"]) for r in rows)],
                device="cuda",
            )
            dist.all_reduce(counts)
            if rank == 0:
                if step == last:
                    save(
                        folder / "model.pt",
                        lambda path: torch.save(policy.model.state_dict(), path),
                    )
                if step % 50 == 0 and (step < last or not branch):
                    state = common if not branch else LOCAL / f"{seed}-branch.pt"
                    if switch_only:
                        state = LOCAL / f"{seed}-switch.pt"
                    save(
                        state,
                        lambda path: torch.save(
                            dict(
                                seed=seed,
                                arm=arm,
                                step=step,
                                master=[m.detach() for m in master],
                                opt=opt.state_dict(),
                            ),
                            path,
                        ),
                    )
                result.update(
                    seed=seed,
                    arm=arm,
                    step=step,
                    answers=128,
                    rewarded=counts[0].item(),
                    tokens=counts[1].item(),
                    seconds=time.time() - t,
                    end=time.time(),
                )
                print(result)
                dump(folder / f"step-{step}.json", result)
                dump(folder / "progress.json", result)
                if step == last:
                    dump(folder / "complete.json", result)
            dist.barrier()
        worker.stdin.close()
        assert worker.wait(timeout=60) == 0
    dist.destroy_process_group()


if __name__ == "__main__":
    assert sys.argv[2:] in ([], ["--switch-only"])
    main(int(sys.argv[1]), switch_only="--switch-only" in sys.argv)
