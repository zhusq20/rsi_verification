import sys
import os
import time
import json
import torch
import torch.distributed as dist
from protocol import (
    ARMS,
    STEPS,
    START,
    OUT,
    WORK,
    SOURCE,
    read,
    save,
    schedule,
    rewards,
)
from online import start_worker, grade
from rollout import write
from train import update, save as atomic
from weights import pack


def main(arm):
    assert arm in ARMS and len(arm) == 1 and torch.cuda.device_count() == 1
    root = OUT / arm
    if (root / "complete.json").exists():
        return
    torch.cuda.set_device(0)
    torch.manual_seed(42)
    work = WORK / OUT.name / arm
    state = work / "state.pt"
    plan = read(OUT / "plan.json")
    assert (
        plan["steps"] == STEPS
        and plan["model_sha"] == read(SOURCE / "A/model-383.json")["sha"]
    )
    batches = schedule()
    dist.init_process_group(
        "nccl", init_method=f"file://{work}/nccl-{os.getpid()}", rank=0, world_size=1
    )
    judge = start_worker(arm)
    from slime_hidden import SlimePolicy, policy_loss
    from sample import sample

    policy = SlimePolicy(0, 16, nccl_port=29431 + ARMS.index(arm))
    master = [torch.nn.Parameter(p.detach().float()) for p in policy.model.parameters()]
    opt = torch.optim.AdamW(master, lr=1e-6, weight_decay=0.0, fused=True)
    ck = torch.load(
        state if state.exists() else START / "state.pt",
        map_location="cpu",
        mmap=True,
        weights_only=True,
    )
    if state.exists():
        assert ck["arm"] == arm and ck["plan"] == plan
        last = ck["step"]
        fixed = None
    else:
        assert (
            ck["step"] == 383
            and ck["arm"] == "A"
            and ck["plan"] == read(SOURCE / "plan.json")
        )
        last = 0
        fixed = torch.load(
            START / "model-383.pt", map_location="cpu", mmap=True, weights_only=True
        )
    with torch.no_grad():
        for (name, p), m, v in zip(
            policy.model.named_parameters(), master, ck["master"], strict=True
        ):
            m.copy_(v)
            p.copy_(m)
            if fixed is not None:
                assert torch.equal(p, fixed[name].to("cuda"))
    opt.load_state_dict(ck["opt"])
    assert opt.param_groups[0]["lr"] == plan["lr"]
    del ck, fixed
    policy.sync()
    print("synced", arm, last, opt.state[master[0]]["step"].item(), flush=True)
    for step, qs in enumerate(batches, 1):
        if step <= last:
            continue
        tick = time.time()
        path = root / f"batch-{step}.jsonl"
        seed = 91000000 + step * 128
        if path.exists():
            rows = [json.loads(line) for line in path.read_text().splitlines()]
        else:
            rows = sample(policy, qs, 4, seed)
            grade(judge, rows, step)
        assert [(r["id"], r["slot"], r["seed"]) for r in rows] == [
            (q["id"], j, seed + 4 * i + j) for i, q in enumerate(qs) for j in range(4)
        ]
        counts = rewards(rows, arm, step)
        if not path.exists():
            write(path, rows)
        stats = update(policy, qs, rows, master, opt, policy_loss=policy_loss)
        if stats["updated"]:
            policy.sync()
        assert counts["active"] * 4 == stats["active"]
        rec = dict(
            step=step,
            arm=arm,
            groups=counts,
            update=stats,
            seconds=time.time() - tick,
            end=time.time(),
        )
        save(root / f"step-{step}.json", rec)
        save(root / "progress.json", rec)
        print(rec, flush=True)
        if step % 32 == 0 or step == STEPS:
            atomic(
                state,
                lambda f: torch.save(
                    dict(
                        step=step,
                        arm=arm,
                        plan=plan,
                        master=[m.detach() for m in master],
                        opt=opt.state_dict(),
                    ),
                    f,
                ),
            )
    judge.stdin.close()
    assert judge.wait(timeout=60) == 0
    pack(policy.model, arm, STEPS)
    policy.engine.shutdown()
    dist.destroy_process_group()
    save(root / "complete.json", dict(arm=arm, step=STEPS))


if __name__ == "__main__":
    main(sys.argv[1])
