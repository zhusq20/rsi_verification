"""Seed-matched weak prefix and three strict continuations."""

import fcntl
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

from freeze import CACHE, OUT, P0, SEED, batch, present
from replica import ARMS, PLAN, load, source, identity, START, SHARED
from selection import DRAWS, jsonl, read, records, save, sha, validate
from factorial import assign


def snapshot(policy, arm, step):
    from weights import pack, restore, path

    meta = OUT / arm / f"model-{step}.json"
    verified = OUT / arm / f"verified-{step}.json"
    if not verified.exists():
        pack(policy.model, arm, step)
        restore(arm, step, check_only=True)
        save(verified, dict(arm=arm, step=step, meta=sha(meta)), freeze=True)
    else:
        import torch

        state = restore(arm, step)
        assert all(
            torch.equal(v.cpu(), state[k]) for k, v in policy.model.named_parameters()
        )
    assert read(verified)["meta"] == sha(meta)
    path(arm, step).unlink(missing_ok=True)
    print("VERIFIED", arm, step, flush=True)


def collect(policy, judge, arm, qs, step):
    from sample import sample

    path = OUT / arm / f"batch-{step}.jsonl"
    if path.exists():
        rows = records(path)
        prior = path.with_name(f"step-{step}.json")
        if prior.exists():
            assert sha(path) == read(prior)["batch_sha"]
    elif step == 201:
        assert arm == "W"
        rows = records(SHARED)
    else:
        rows = sample(policy, qs, DRAWS, SEED * 1_000_000 + 128 * step)
        req = [
            dict(
                id=r["id"],
                show=qs[i // DRAWS]["show"],
                stopped=r["stopped"],
                response=r["response"],
            )
            for i, r in enumerate(rows)
        ]
        print(json.dumps(req), file=judge.stdin, flush=True)
        results = json.loads(judge.stdout.readline())
        for r, request, status in zip(rows, req, results, strict=True):
            r.update(show=request["show"], tests=status)
    validate(rows, qs, SEED, step)
    counts = assign(rows, "W" if arm == "W" else "S")
    jsonl(path, rows)
    return rows, counts, sha(path)


def train(arm):
    assert arm in ARMS and Path(os.environ["OUT"]) == OUT
    plan, pool, schedule = load()
    FIRST, LAST = (201, 300) if arm == "W" else (301, 400)
    root = OUT / arm
    if (root / "complete.json").exists():
        return
    assert os.environ["CUDA_VISIBLE_DEVICES"].isdigit()
    work = CACHE / arm
    work.mkdir(exist_ok=True)
    lock = (work / "train.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    state = work / "state.pt"
    import torch
    import torch.distributed as dist
    from objective import update
    from rollout import prompt
    from weights import restore
    from slime_hidden import SlimePolicy, policy_loss

    meta = identity(arm)
    if arm != "WS":
        assert plan["sources"][arm] == meta
    if arm in ("W", "Skip-S"):
        assert sha(START) == meta["sha"]
    folder, initial_arm, initial_step = source(arm)
    torch.cuda.set_device(0)
    assert torch.cuda.device_count() == 1
    torch.manual_seed(SEED)
    dist.init_process_group(
        "nccl", init_method=f"file://{work}/nccl-{os.getpid()}", rank=0, world_size=1
    )
    judge = subprocess.Popen(
        ["/opt/conda/bin/python", "-B", str(P0 / "judge_pair.py")],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        text=True,
        env=dict(os.environ, CUDA_VISIBLE_DEVICES=""),
    )
    assert judge.stdout.readline().strip() == "READY"
    policy = SlimePolicy(
        0,
        plan["questions"],
        nccl_port=30801 + int(os.environ["CUDA_VISIBLE_DEVICES"]),
        seed=SEED,
    )
    try:
        last = FIRST - 1
        if not state.exists():
            initial = (
                torch.load(START, map_location="cpu", mmap=True, weights_only=True)
                if initial_step == 200
                else restore(initial_arm, initial_step, source=folder)
            )
            policy.model.load_state_dict(initial, strict=True)
            assert all(
                torch.equal(t.cpu(), initial[k])
                for k, t in policy.model.named_parameters()
            )
            del initial
        master = [
            torch.nn.Parameter(p.detach().float()) for p in policy.model.parameters()
        ]
        opt = torch.optim.AdamW(master, lr=plan["lr"], weight_decay=0.0, fused=True)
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
            assert FIRST <= last <= LAST and (root / f"step-{last}.json").exists()
        policy.sync()
        save(
            root / f"start-{last + 1}.json",
            dict(
                step=last,
                arm=arm,
                optimizer_states=len(opt.state),
                gpu=os.environ["CUDA_VISIBLE_DEVICES"],
                plan_sha=sha(PLAN),
                source=meta,
                parameters=policy.n,
            ),
        )
        print("READY", arm, last, policy.n)
        wall = time.monotonic()
        for step in range(last + 1, LAST + 1):
            t = time.monotonic()
            qs = [
                present(pool[r["id"]], r["show"], r["show"])
                for r in batch(schedule, step)
            ]
            rows, counts, batch_sha = collect(policy, judge, arm, qs, step)
            t1 = time.monotonic()
            inputs = {q["id"]: prompt(policy.tok, q) for q in qs}
            samples = []
            stats = update(
                policy.model,
                inputs,
                rows,
                samples,
                master,
                opt,
                policy_loss,
                plan["replay_weight"],
            )
            if stats["updated"]:
                policy.sync()
            assert stats["active"] == counts["active"] * DRAWS
            assert len(stats["replay_nll"]) == 0
            rec = dict(
                step=step,
                arm=arm,
                groups=counts,
                replay=dict(selected=[]),
                update=stats,
                batch_sha=batch_sha,
                truncated=sum(not r["stopped"] for r in rows),
                invalid=sum(not r["valid"] for r in rows),
                tokens=sum(len(r["tokens"]) for r in rows),
                seconds=time.monotonic() - t,
                generate_grade=t1 - t,
                end=time.time(),
                gpu_peak_allocated_gib=torch.cuda.max_memory_allocated() / 2**30,
            )
            info = root / f"step-{step}.json"
            if info.exists():
                previous = read(info)
                for name in ("batch_sha", "groups", "replay", "update"):
                    assert previous[name] == rec[name], (
                        step,
                        name,
                        previous[name],
                        rec[name],
                    )
                rec = previous
            else:
                save(info, rec, freeze=True)
            save(root / "progress.json", rec)
            print(
                "STEP",
                step,
                arm,
                counts,
                0,
                round(rec["seconds"], 2),
                flush=True,
            )
            if step == LAST:
                snapshot(policy, arm, step)
            if step % 20 == 0 and step < LAST:
                with (CACHE.parent / "replay-state.lock").open("a") as guard:
                    fcntl.flock(guard, fcntl.LOCK_EX)
                    if shutil.disk_usage(work).free >= 36 * 2**30:
                        tmp = state.with_suffix(".partial")
                        torch.save(
                            dict(
                                plan=plan,
                                arm=arm,
                                step=step,
                                master=[m.detach() for m in master],
                                opt=opt.state_dict(),
                            ),
                            tmp,
                        )
                        tmp.replace(state)
        elapsed = time.monotonic() - wall
    finally:
        judge.stdin.close()
        judge.wait(timeout=60)
        policy.engine.shutdown()
        dist.destroy_process_group()
    assert judge.returncode == 0
    save(
        root / "complete.json",
        dict(
            arm=arm,
            step=LAST,
            plan_sha=sha(PLAN),
            seconds_since_resume=elapsed,
            resumed_from=last,
        ),
    )
    state.unlink(missing_ok=True)


if __name__ == "__main__":
    train(sys.argv[1])
