"""Single GPU per arm. Checkpoint the FP32 optimizer for local restart."""

import fcntl
import os
import shutil
import sys
import time
from weights import pack, path as cached_weights
import torch
import torch.distributed as dist
from design import (
    OUT,
    WORK,
    SEED,
    SUPPORTED,
    STEPS,
    CHECKS,
    load,
    read,
    save,
    schedule,
    sample_start,
    apply,
)
from grade import start, grade
from rollout import Policy, write
from train import update, save as atomic


def run(arm):
    assert arm in SUPPORTED and len(arm) == 1
    torch.cuda.set_device(0)
    assert torch.cuda.device_count() == 1
    torch.manual_seed(SEED)
    root = OUT / arm
    root.mkdir(exist_ok=True)
    if (root / "complete.json").exists():
        return
    batches = schedule(load("train"))
    plan = read(OUT / "plan.json")
    assert arm in plan["arms"]
    assert (
        plan["steps"] == STEPS
        and plan["checkpoints"] == CHECKS
        and plan["seed"] == SEED
    )
    work = WORK / OUT.name / arm
    work.mkdir(exist_ok=True, parents=True)
    state = work / "state.pt"
    dist.init_process_group(
        "nccl", init_method=f"file://{work}/nccl-{os.getpid()}", rank=0, world_size=1
    )
    judge = start("train")
    accelerated = plan.get("engine") == "sglang"
    if accelerated:
        from slime_hidden import SlimePolicy, policy_loss
        from sample import sample

        policy = SlimePolicy(0, 16, nccl_port=29871 + SUPPORTED.index(arm), seed=SEED)
    else:
        policy_loss = None
        policy = Policy(48, 4096, full_prefill=True)
    master = [torch.nn.Parameter(p.detach().float()) for p in policy.model.parameters()]
    opt = torch.optim.AdamW(master, lr=1e-6, weight_decay=0.0, fused=True)
    last = 0
    if state.is_file():
        ck = torch.load(state, map_location="cpu", mmap=True, weights_only=True)
        assert ck["arm"] == arm and ck["plan"] == plan
        with torch.no_grad():
            for p, m, v in zip(
                policy.model.parameters(), master, ck["master"], strict=True
            ):
                m.copy_(v)
                p.copy_(m)
        opt.load_state_dict(ck["opt"])
        last = ck["step"]
        del ck

    if last and accelerated:
        policy.sync()

    def snapshot(step):
        pack(policy.model, arm, step)
        if plan.get("transient_cache"):
            # pack() checks the shared copy before publishing its metadata.
            cached_weights(arm, step).unlink()

    if last in CHECKS and not (root / f"model-{last}.json").exists():
        snapshot(last)
    for step, batch in enumerate(batches, 1):
        if step <= last:
            continue
        t = time.time()
        qs = [{k: q[k] for k in ("id", "prompt", "examples")} for q in batch]
        path = root / f"batch-{step}.jsonl"
        if path.exists():
            import json

            rows = [json.loads(s) for s in path.read_text().splitlines()]

        else:
            if accelerated:
                rows = sample(policy, qs, 4, sample_start(step))
            else:
                rows = policy.generate(qs, 4, SEED * 1_000_000 + step, check=step == 1)
            grade(judge, rows)
        assert [(r["id"], r["slot"], r["seed"]) for r in rows] == [
            (
                q["id"],
                i,
                sample_start(step) + 4 * j + i
                if accelerated
                else SEED * 1_000_000 + step,
            )
            for j, q in enumerate(qs)
            for i in range(4)
        ]
        counts = apply(rows, arm, step)
        if not path.exists():
            write(path, rows)
        t1 = time.time()
        stats = update(policy, qs, rows, master, opt, policy_loss=policy_loss)
        if accelerated and stats["updated"]:
            policy.sync()
        assert stats["active"] == counts["active"] * 4
        rec = dict(
            step=step,
            arm=arm,
            groups=counts,
            update=stats,
            seconds=time.time() - t,
            generate_grade=t1 - t,
            end=time.time(),
        )
        save(root / f"step-{step}.json", rec)
        save(root / "progress.json", rec)
        print(rec, flush=True)
        if step % 32 == 0 or step in CHECKS:
            # One temporary FP32 optimizer at a time across paired arms.
            with (work.parent / "checkpoint.lock").open("a") as guard:
                if plan.get("transient_cache"):
                    fcntl.flock(guard, fcntl.LOCK_EX)
                if (
                    not plan.get("transient_cache")
                    or shutil.disk_usage(work).free >= 24 * 2**30
                ):
                    atomic(
                        state,
                        lambda path: torch.save(
                            dict(
                                step=step,
                                arm=arm,
                                plan=plan,
                                master=[p.detach() for p in master],
                                opt=opt.state_dict(),
                            ),
                            path,
                        ),
                    )
                else:
                    # Resume can replay saved batches from the previous optimizer.
                    print(
                        "Low scratch space: keeping previous optimizer",
                        step,
                        flush=True,
                    )
                if step in CHECKS:
                    snapshot(step)
    judge.stdin.close()
    assert judge.wait(timeout=60) == 0
    if accelerated:
        policy.engine.shutdown()
    dist.destroy_process_group()
    save(root / "complete.json", dict(arm=arm, step=STEPS))
    if plan.get("transient_cache"):
        # This run only needs the optimizer until training has finished.
        state.unlink(missing_ok=True)


if __name__ == "__main__":
    run(sys.argv[1])
