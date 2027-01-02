"""One on-policy GRPO update per batch, one complete FP32 AdamW replica per GPU."""

import datetime
import json
import os
import random
import sys
import time
from pathlib import Path

import torch
import torch.distributed as dist
from plan import (
    ANSWERS,
    JUDGE,
    JUDGE_SHA256,
    BATCH,
    EVAL_STEPS,
    FORMATION_STEPS,
    REPAIR_STEPS,
    assign,
    groups,
    training_order,
)
from rollout import OUT, Policy, prompt, read, write
from score import score


def atomic(path, obj):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(obj, indent=2))
    temp.replace(path)


def wait(path):
    deadline = time.monotonic() + 3600
    while not path.exists():
        if time.monotonic() > deadline:
            raise TimeoutError(path)
        time.sleep(0.3)
    return path


def update(policy, qs, rows, master, opt, *, policy_loss=None):
    params = list(policy.model.parameters())
    inputs = {q["id"]: prompt(policy.tok, q) for q in qs}
    active = [r for r in rows if r["adv"]]
    count = torch.tensor(len(active), device="cuda")
    dist.all_reduce(count)
    if count.item() == 0:
        return dict(norm=0.0, active=0, updated=False)
    # Equal weight for each question even when the response count changes.
    # One on-policy pass means ratio=1, with the derivative of log probability.
    opt.zero_grad(set_to_none=True)
    policy.model.zero_grad(set_to_none=True)
    for r in active:
        tail = r["tokens"]
        ids = torch.tensor([inputs[r["id"]] + tail], device="cuda")
        logits = policy.model(
            input_ids=ids[:, :-1], use_cache=False, logits_to_keep=len(tail)
        ).logits[0]
        targets = ids[0, -len(tail) :]
        if policy_loss is None:
            loss = torch.nn.functional.cross_entropy(logits.float() / 0.75, targets)
            loss = loss * (r["adv"] / r["size"] / len(qs))
        else:
            loss = policy_loss(logits, targets, r["adv"]) / (r["size"] * len(qs))
        loss.backward()
        del loss, logits
    for p, fp in zip(params, master, strict=True):
        if active and p.grad is None:
            raise RuntimeError("Unused parameter")
        fp.grad = p.grad.float() if active else torch.zeros_like(fp)
        p.grad = None
        dist.all_reduce(fp.grad, op=dist.ReduceOp.AVG)
    norm = torch.nn.utils.clip_grad_norm_(master, 1.0, error_if_nonfinite=True)
    before = master[0].detach().clone()
    opt.step()
    opt.zero_grad(set_to_none=True)
    delta = (before - master[0]).norm().item()
    assert delta > 0 and torch.isfinite(norm)
    with torch.no_grad():
        torch._foreach_copy_(params, master)
        check = torch.stack([p.norm() for p in master])
        replicas = [torch.empty_like(check) for _ in range(dist.get_world_size())]
        dist.all_gather(replicas, check)
        assert torch.isfinite(check).all() and all(
            torch.equal(check, x) for x in replicas
        )
    return dict(
        norm=norm.item(),
        active=count.item(),
        updated=True,
        embedding_delta=delta,
        replicas_match=True,
    )


def save(path, action):
    tmp = path.with_suffix(".partial")
    action(tmp)
    tmp.replace(path)


def main(task, seed, arm):
    rank = int(os.environ["LOCAL_RANK"])
    gpu = int(os.environ["CUDA_VISIBLE_DEVICES"].split(",")[rank])
    torch.cuda.set_device(rank)
    dist.init_process_group("nccl", timeout=datetime.timedelta(minutes=25))
    assert dist.get_world_size() == 4
    torch.manual_seed(seed)
    parent = {"A": "T", "B": "W", "C": "W", "D": "R", "E": "W", "F": "W"}.get(arm)
    assert parent or arm in ("W", "T", "P", "R")
    first, last = (
        (FORMATION_STEPS + 1, FORMATION_STEPS + REPAIR_STEPS)
        if parent
        else (1, FORMATION_STEPS)
    )
    root = OUT / task / f"seed-{seed}"
    folder = root / arm
    folder.mkdir(parents=True, exist_ok=True)
    k = ANSWERS[task]
    data = read(OUT / (task + ("_repair.jsonl" if parent else "_formation.jsonl")))
    data = training_order(data, seed, first, last - first + 1)
    plan = dict(
        arm=arm,
        task=task,
        seed=seed,
        first=first,
        last=last,
        lr=1e-6,
        k=k,
        model="Qwen3-1.7B",
        judge=JUDGE if task == "math" else "unit-tests",
        judge_sha256=JUDGE_SHA256 if task == "math" else None,
        dp=4,
        algorithm="on-policy GRPO",
        precision="BF16 weights, FP32 master and AdamW",
        trainable="full",
        batch=BATCH,
        limit=2048,
    )
    local = Path(os.environ["WORK"]) / f"{OUT.name}-{task}-{seed}-{arm}.pt"
    if (folder / "complete.json").exists():
        return
    if (folder / "run.json").exists():
        assert json.loads((folder / "run.json").read_text()) == plan
    if rank == 0:
        atomic(folder / "run.json", plan)
    src = local if local.exists() else (root / parent / "state.pt" if parent else None)
    policy = Policy(8 * k, 4096)
    master = [torch.nn.Parameter(p.detach().float()) for p in policy.model.parameters()]
    opt = torch.optim.AdamW(master, lr=plan["lr"], weight_decay=0.0, fused=True)
    start = first
    if not src and (folder / "progress.json").exists():
        raise RuntimeError("Missing rolling optimizer state for an existing run")
    if src:
        obj = torch.load(src, map_location="cpu", weights_only=True, mmap=True)
        assert obj["task"] == task and obj["seed"] == seed and obj["k"] == k
        assert obj["arm"] == (arm if src == local else parent)
        if src == local:
            for name, value in plan.items():
                assert obj[name] == value, name
        else:
            assert obj["judge_sha256"] == plan["judge_sha256"]
        start = obj["step"] + 1
        assert first <= start <= last + 1 and (src == local or start == first)
        with torch.no_grad():
            for fp, p, t in zip(
                master, policy.model.parameters(), obj["master"], strict=True
            ):
                fp.copy_(t)
                p.copy_(fp)
        opt.load_state_dict(obj["opt"])
        del obj
    if start == 1:
        assert src is None and not opt.state
        assert not (folder / "step-1.json").exists()
    if rank == 0:
        atomic(
            folder / f"start-{start}.json",
            dict(
                initial_step=start - 1,
                source=str(src) if src else os.environ["MODEL"],
                optimizer_states=len(opt.state),
                **plan,
            ),
        )
    dist.barrier()
    print("READY", plan, "start", start, "gpu", gpu)
    for step in range(start, last + 1):
        t = time.time()
        batch = data[(step - first) * BATCH : (step - first + 1) * BATCH]
        qs = batch[rank * 8 : rank * 8 + 8]
        shared = step == first and arm in ("T", "P", "W", "R", "B", "C", "E", "F")
        leader = "B" if parent else "W"
        base = root / leader if shared else folder
        path = base / f"sample-{step}-{rank}.jsonl"
        if shared and arm != leader:
            wait(path)
        if not path.exists():
            rows = policy.generate(qs, k, seed * 1000000 + step * 100 + rank)
            score(qs, rows, gpu)
            write(path, rows)
        else:
            rows = read(path)
        assert [r["id"] for r in rows] == [q["id"] for q in qs for _ in range(k)]
        if arm in ("E", "F"):
            failed = [
                q["id"] for q, b in zip(qs, groups(rows)) if not any(r["T"] for r in b)
            ]
            all_failed = [None] * 4
            dist.all_gather_object(all_failed, failed)
            failed = sum(all_failed, [])
            rng = random.Random(seed * 9000 + step)
            order = rng.sample([q["id"] for q in batch], 32)
            if arm == "F":
                order.sort(key=lambda x: x not in failed)
            extra = [q for q in qs if q["id"] in order[:8]]
            if extra:
                added = policy.generate(
                    extra, k, seed * 1000000 + step * 100 + rank + 10
                )
                score(extra, added, gpu)
                for r in added:
                    r["slot"] += k
                rows += added
        elapsed = time.time() - t
        if arm == "R":
            all_rows = [None] * 4
            dist.all_gather_object(
                all_rows,
                [dict(id=r["id"], valid=r["valid"], T=r["T"], W=r["W"]) for r in rows],
            )
            merged = sum(all_rows, [])
            quota = json.loads(wait(root / "W" / f"step-{step}.json").read_text())[
                "extra"
            ]
            assign(merged, arm, seed, step, quota)
            for x, y in zip(
                rows, merged[rank * 8 * k : (rank + 1) * 8 * k], strict=True
            ):
                x.update(y)
        else:
            assign(rows, arm, seed, step)
        write(folder / f"paid-{step}-{rank}.jsonl", rows)
        result = update(policy, qs, rows, master, opt)
        nums = torch.tensor(
            [
                len(rows),
                sum(r["T"] for r in rows),
                sum(r["W"] and not r["T"] for r in rows),
                sum(not r["valid"] for r in rows),
                sum(r["reward"] and not r["T"] for r in rows),
                sum(len(r["tokens"]) for r in rows),
                sum(r["judge"] == "NA" for r in rows),
                sum(r["W"] and not r["reward"] for r in rows),
            ],
            device="cuda",
        )
        dist.all_reduce(nums)
        if rank == 0:
            result.update(
                zip(
                    (
                        "answers",
                        "correct",
                        "extra",
                        "invalid",
                        "paid_wrong",
                        "generated",
                        "unjudged",
                        "removed",
                    ),
                    nums.tolist(),
                )
            )
            result.update(
                step=step,
                arm=arm,
                parameters=policy.n,
                sampling_and_scoring_s=round(elapsed, 2),
                elapsed_s=round(time.time() - t, 2),
                peak_GiB=round(torch.cuda.max_memory_allocated() / 2**30, 2),
            )
            if arm == "R":
                result["quota"] = quota
            print("STEP", json.dumps(result))
            atomic(folder / f"step-{step}.json", result)
            atomic(folder / "progress.json", result)
            if step in EVAL_STEPS or (parent and (step - first + 1) % 12 == 0):
                save(
                    folder / f"model-{step}.pt",
                    lambda p: torch.save(policy.model.state_dict(), p),
                )
            if step == last or step == first or step % 10 == 0:
                target = (
                    folder / "state.pt"
                    if step == last and arm in ("W", "R", "T", "P")
                    else local
                )
                if step < last or target != local:
                    save(
                        target,
                        lambda p: torch.save(
                            dict(
                                master=[m.detach() for m in master],
                                opt=opt.state_dict(),
                                step=step,
                                **plan,
                            ),
                            p,
                        ),
                    )
        dist.barrier()
    if rank == 0:
        atomic(folder / "complete.json", dict(step=last, **plan))
        local.unlink(missing_ok=True)
    dist.destroy_process_group()


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]), sys.argv[3])
