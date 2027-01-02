"""Independent full-parameter training. No shared generation or model-based judge."""

import datetime
import json
import os
import sys
import time
from pathlib import Path

import torch
import torch.distributed as dist

from design import OUT, CHECKS, SEED, STEPS, load, sha
from rollout import Policy, write
from sandbox import grade_programs
from train import atomic, update, save
from plan import assign


def pay(qs, rows, step):
    assert len(qs) == len({q["id"] for q in qs})
    assert all(len(q["examples"]) == 1 and not q["hidden"] for q in qs)
    assert [(r["id"], r["slot"]) for r in rows] == [
        (q["id"], i) for q in qs for i in range(4)
    ]
    for attempt in range(3):
        try:
            grade_programs(qs, rows)
            break
        except RuntimeError as e:
            print("SANDBOX_RETRY", step, attempt, str(e))
            if attempt == 2:
                raise
            time.sleep(1)
    # Both legacy fields coincide because only the one payable test is run.
    assert all(r["T"] == r["W"] and r["judge"] is None for r in rows)
    assign(rows, "T", SEED, step)
    for i, r in enumerate(rows):
        q = qs[i // 4]
        assert r["reward"] == int(r.pop("T")) and r.pop("W") == bool(r["reward"])
        r.update(show=q["show"], pay=q["pay"])


def main(arm):
    rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(rank)
    dist.init_process_group("nccl", timeout=datetime.timedelta(minutes=25))
    assert dist.get_world_size() == 4
    data = load(arm)
    folder = OUT / arm
    folder.mkdir(exist_ok=True)
    state = Path(os.environ["WORK"]) / f"{OUT.name}-{arm}-{SEED}.pt"
    plan = dict(
        arm=arm,
        seed=SEED,
        source=os.environ["MODEL"],
        model="Qwen3-1.7B",
        settings_sha256=sha(OUT / "settings.json"),
        steps=STEPS,
        batch=32,
        answers_per_task=4,
        lr=1e-6,
        temperature=0.75,
        limit=2048,
        algorithm="full GRPO",
        judge="one unit test",
        checkpoints=CHECKS,
    )
    torch.manual_seed(SEED)
    policy = Policy(32, 4096, full_prefill=True)
    master = [torch.nn.Parameter(p.detach().float()) for p in policy.model.parameters()]
    opt = torch.optim.AdamW(master, lr=plan["lr"], weight_decay=0.0, fused=True)
    start = 1
    if os.getenv("RESUME") == "1":
        obj = torch.load(state, map_location="cpu", mmap=True, weights_only=True)
        assert obj["plan"] == plan and obj["step"] < STEPS
        with torch.no_grad():
            for p, m, t in zip(
                policy.model.parameters(), master, obj["master"], strict=True
            ):
                m.copy_(t)
                p.copy_(m)
        opt.load_state_dict(obj["opt"])
        start = obj["step"] + 1
        del obj
    else:
        if state.exists() or (folder / "progress.json").exists() or opt.state:
            raise RuntimeError("Refusing to mix runs")
    if rank == 0:
        atomic(
            folder / f"start-{start}.json",
            dict(initial_step=start - 1, optimizer_states=len(opt.state), **plan),
        )
    dist.barrier()
    print("READY", rank, arm, start)
    for step in range(start, STEPS + 1):
        t = time.time()
        pos = (step - 1) * 32 + rank * 8
        qs = data[pos : pos + 8]
        rows = policy.generate(qs, 4, SEED * 1000000 + step * 100 + rank)
        generation = time.time() - t
        pay(qs, rows, step)
        write(folder / f"paid-{step}-{rank}.jsonl", rows)
        scored = time.time() - t
        result = update(policy, qs, rows, master, opt)
        values = torch.tensor(
            [
                len(rows),
                sum(r["reward"] for r in rows),
                sum(not r["valid"] for r in rows),
                sum(len(r["tokens"]) for r in rows),
                sum(r["pay"] == r["show"] for r in rows),
            ],
            device="cuda",
        )
        dist.all_reduce(values)
        if rank == 0:
            result.update(
                zip(
                    ("answers", "rewarded", "invalid", "generated", "matched_answers"),
                    values.tolist(),
                    strict=True,
                )
            )
            result.update(
                arm=arm,
                step=step,
                parameters=policy.n,
                generation_s=round(generation, 2),
                sampling_and_scoring_s=round(scored, 2),
                compute_s=round(time.time() - t, 2),
                peak_GiB=round(torch.cuda.max_memory_allocated() / 2**30, 2),
            )
            assert result["answers"] == 128
            if step in CHECKS:
                save(
                    folder / f"model-{step}.pt",
                    lambda p: torch.save(policy.model.state_dict(), p),
                )
            if step in (1, STEPS) or step % 10 == 0:
                save(
                    state,
                    lambda p: torch.save(
                        dict(
                            plan=plan,
                            master=[m.detach() for m in master],
                            opt=opt.state_dict(),
                            step=step,
                        ),
                        p,
                    ),
                )
            result.update(elapsed_s=round(time.time() - t, 2), end=time.time())
            print("STEP", json.dumps(result))
            atomic(folder / f"step-{step}.json", result)
            atomic(folder / "progress.json", result)
        dist.barrier()
    if rank == 0:
        atomic(folder / "complete.json", dict(step=STEPS, **plan))
    dist.destroy_process_group()


if __name__ == "__main__":
    main(sys.argv[1])
