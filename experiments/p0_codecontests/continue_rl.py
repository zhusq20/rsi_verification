"""Run one independent continuation, replaying saved batches on restart."""

import fcntl
import json
import os
import shutil
import subprocess
import sys
import time

from protocol import (
    HERE,
    PLAN,
    OUT,
    CACHE,
    SEED,
    CHECKS,
    ARMS,
    SOURCE_SHA,
    questions,
    training,
    read,
    save,
    readfile,
    score,
    sample_start,
    sha,
    tests,
)


def collect(policy, judge, qs, step, arm):
    from rollout import write
    from sample import sample

    folder = OUT / arm
    file = folder / f"batch-{step}.jsonl"
    shared = OUT / "shared-201.jsonl"
    if file.exists():
        rows = readfile(file)
        assert (
            read(folder / f"step-{step}.json")["batch_sha"] == sha(file)
            if (folder / f"step-{step}.json").exists()
            else True
        )
    elif step == 201 and shared.exists():
        rows = readfile(shared)
    else:
        assert step != 201 or arm == ARMS[0]
        rows = sample(
            policy,
            [dict(id=q["id"], prompt=q["prompt"], examples=[]) for q in qs],
            4,
            sample_start(step),
        )
        req = [
            dict(
                id=r["id"],
                show=qs[i // 4]["show"],
                stopped=r["stopped"],
                response=r["response"],
            )
            for i, r in enumerate(rows)
        ]
        print(json.dumps(req), file=judge.stdin, flush=True)
        statuses = json.loads(judge.stdout.readline())
        for r, request, status in zip(rows, req, statuses, strict=True):
            r.update(show=request["show"], tests=status)
        if step == 201:
            write(shared, rows)
    assert [(r["id"], r["show"], r["slot"], r["seed"]) for r in rows] == [
        (q["id"], q["show"], k, sample_start(step) + i * 4 + k)
        for i, q in enumerate(qs)
        for k in range(4)
    ]
    assert len(rows) == 128 and all(
        len(r["tests"]) == 2
        and set(r["tests"]) <= {"pass", "wrong", "invalid", "runtime", "timeout"}
        and (r["stopped"] or r["tests"] == ["invalid", "invalid"])
        for r in rows
    )
    counts = score(rows, arm, step)
    if not file.exists():
        write(file, rows)
    return rows, counts, sha(file)


def run(arm):
    import torch
    import torch.distributed as dist
    from train import update, save as atomic
    from weights import pack, restore, path
    from slime_hidden import SlimePolicy, policy_loss

    tests()
    plan = read(OUT / "plan.json")
    assert plan == read(PLAN) and arm in ARMS
    root = OUT / arm
    if (root / "complete.json").exists():
        return
    work = CACHE / arm
    work.mkdir(exist_ok=True)
    lock = (work / "train.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    state = work / "state.pt"
    assert sha(CACHE / "start.pt") == SOURCE_SHA == plan["source_sha256"]
    pool, sched = training()
    torch.cuda.set_device(0)
    assert torch.cuda.device_count() == 1
    torch.manual_seed(SEED)
    dist.init_process_group(
        "nccl", init_method=f"file://{work}/nccl-{os.getpid()}", rank=0, world_size=1
    )
    judge = subprocess.Popen(
        ["/opt/conda/bin/python", "-B", str(HERE / "judge_pair.py")],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        text=True,
        env=dict(os.environ, CUDA_VISIBLE_DEVICES=""),
    )
    assert judge.stdout.readline().strip() == "READY"
    port = 29471 + 4 * (SEED // 100) + ARMS.index(arm)
    policy = SlimePolicy(0, 32, nccl_port=port, seed=SEED)
    initial = torch.load(
        CACHE / "start.pt", map_location="cpu", mmap=True, weights_only=True
    )
    assert torch.equal(initial["model.embed_tokens.weight"], initial["lm_head.weight"])
    policy.model.load_state_dict(initial, strict=True)
    assert all(
        torch.equal(t.cpu(), initial[k]) for k, t in policy.model.named_parameters()
    )
    del initial
    master = [torch.nn.Parameter(p.detach().float()) for p in policy.model.parameters()]
    opt = torch.optim.AdamW(master, lr=plan["lr"], weight_decay=0.0, fused=True)
    last = 200
    if state.exists():
        ck = torch.load(state, map_location="cpu", mmap=True, weights_only=True)
        assert ck["plan"] == plan and ck["arm"] == arm
        with torch.no_grad():
            for p, m, v in zip(
                policy.model.parameters(), master, ck["master"], strict=True
            ):
                m.copy_(v)
                p.copy_(m)
        opt.load_state_dict(ck["opt"])
        last = ck["step"]
        del ck
    else:
        assert not opt.state
    policy.sync()
    save(
        root / f"start-{last + 1}.json",
        dict(
            step=last,
            arm=arm,
            optimizer_states=len(opt.state),
            gpu=os.environ["CUDA_VISIBLE_DEVICES"],
            plan_sha=sha(OUT / "plan.json"),
            source_sha=SOURCE_SHA,
            parameters=policy.n,
        ),
    )
    print("READY", arm, last, policy.n)

    def snapshot(step):
        if (root / f"verified-{step}.json").exists():
            assert (
                sha(root / f"model-{step}.zst")
                == read(root / f"model-{step}.json")["packed"]
            )
            return
        pack(policy.model, arm, step)
        restore(arm, step, check_only=True)
        save(
            root / f"verified-{step}.json",
            dict(step=step, arm=arm, meta=sha(root / f"model-{step}.json")),
        )
        path(arm, step).unlink(missing_ok=True)

    if last in CHECKS:
        snapshot(last)
    for step in range(last + 1, 401):
        t = time.time()
        qs = questions(pool, sched, step)
        rows, counts, batch_sha = collect(policy, judge, qs, step, arm)
        t1 = time.time()
        stats = update(policy, qs, rows, master, opt, policy_loss=policy_loss)
        if stats["updated"]:
            policy.sync()
        assert stats["active"] == counts["active"] * 4
        rec = dict(
            step=step,
            arm=arm,
            groups=counts,
            update=stats,
            batch_sha=batch_sha,
            truncated=sum(not r["stopped"] for r in rows),
            invalid=sum(not r["valid"] for r in rows),
            tokens=sum(len(r["tokens"]) for r in rows),
            seconds=time.time() - t,
            generate_grade=t1 - t,
            end=time.time(),
        )
        save(root / f"step-{step}.json", rec)
        save(root / "progress.json", rec)
        print("STEP", json.dumps(rec))
        if step % 25 == 0:
            with (CACHE / "state.lock").open("a") as guard:
                fcntl.flock(guard, fcntl.LOCK_EX)
                if shutil.disk_usage(work).free >= 24 * 2**30:
                    atomic(
                        state,
                        lambda p: torch.save(
                            dict(
                                plan=plan,
                                arm=arm,
                                step=step,
                                master=[m.detach() for m in master],
                                opt=opt.state_dict(),
                            ),
                            p,
                        ),
                    )
        if step in CHECKS:
            snapshot(step)
    judge.stdin.close()
    assert judge.wait(timeout=60) == 0
    policy.engine.shutdown()
    dist.destroy_process_group()
    save(root / "complete.json", dict(arm=arm, step=400))
    state.unlink(missing_ok=True)


if __name__ == "__main__":
    run(sys.argv[1])
