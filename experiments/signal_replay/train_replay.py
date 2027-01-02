"""One preemptible, single-GPU online continuation. Launch via idle_run.py."""

import fcntl
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

from freeze import CACHE, OUT, PLAN, PREFIX, P0, SEED, batch, load, present
from factorial import NEW, assign, observations, verify as verify_controls
from selection import (
    ARMS,
    FIRST,
    LAST,
    DRAWS,
    jsonl,
    key,
    read,
    records,
    save,
    select,
    sha,
    strict_score,
    validate,
)


def collect(policy, judge, arm, qs, bank, step):
    from sample import sample

    path = OUT / arm / f"batch-{step}.jsonl"
    shared = OUT / "shared-301.jsonl"
    if path.exists():
        rows = records(path)
        prior = path.with_name(f"step-{step}.json")
        if prior.exists():
            assert sha(path) == read(prior)["batch_sha"]
    elif step == FIRST and shared.exists():
        rows = records(shared)
    else:
        assert step != FIRST or arm == "S"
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
    if arm in NEW:
        counts = assign(rows, arm)
        replay = select("S", bank, rows, SEED, step)
    else:
        counts = strict_score(rows)
        replay = select(arm, bank, rows, SEED, step)
    assert replay["triggered"] == counts["stalled"]
    jsonl(path, rows)
    if step == FIRST:
        if arm == "S":
            jsonl(shared, rows)
        if arm in NEW:
            assert observations(rows) == observations(records(shared))
        else:
            assert sha(shared) == sha(path)
    return rows, counts, replay, sha(path)


def snapshot(policy, arm):
    from weights import pack, restore, path

    root = OUT / arm
    verified = root / f"verified-{LAST}.json"
    meta = root / f"model-{LAST}.json"
    if not verified.exists():
        pack(policy.model, arm, LAST)
        restore(arm, LAST, check_only=True)
        save(verified, dict(step=LAST, arm=arm, meta=sha(meta)), freeze=True)
    assert read(verified)["meta"] == sha(meta)
    assert read(meta)["packed"] == sha(root / f"model-{LAST}.zst")
    path(arm, LAST).unlink(missing_ok=True)


def train(arm):
    assert (
        os.environ.get("REPLAY_GPU_RUN")
        and os.environ["CUDA_VISIBLE_DEVICES"].isdigit()
    )
    assert arm in (*ARMS, *NEW) and Path(os.environ["OUT"]) == OUT
    plan, pool, schedule, bank = load()
    if arm in NEW:
        plan = {**plan, "factorial": verify_controls()}
    assert plan["first"] == FIRST and plan["last"] == LAST
    assert plan["replay_temperature"] == 1.0 and plan["temperature"] == 0.75
    root = OUT / arm
    if (root / "complete.json").exists():
        return
    if SEED == 42:
        assert sha(OUT / "shared-301.jsonl") == plan["shared_301_sha256"]
    if arm in NEW:
        save(root / "factorial.json", plan["factorial"], freeze=True)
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

    assert sha(PREFIX / "A/model-300.json") == plan["source_meta_sha256"]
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
        nccl_port=30701 + int(os.environ["CUDA_VISIBLE_DEVICES"]),
        seed=SEED,
    )
    try:
        last = FIRST - 1
        if not state.exists():
            initial = restore("A", last, source=PREFIX)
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
                source_raw_sha=plan["source_raw_sha256"],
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
            rows, counts, replay, batch_sha = collect(
                policy, judge, arm, qs, bank, step
            )
            t1 = time.monotonic()
            inputs = {q["id"]: prompt(policy.tok, q) for q in qs}
            samples = []
            for item in replay["selected"]:
                k, j = key(item)
                old = bank[k, j]
                # A random draw can show the opposite example of a current question.
                # Always reconstruct its own prompt, never look up the batch by id.
                old_prompt = prompt(policy.tok, present(pool[k], j, j))
                assert (
                    policy.tok.decode(old["tokens"], skip_special_tokens=True)
                    == old["response"]
                )
                samples.append((old_prompt, old["tokens"]))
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
            assert len(stats["replay_nll"]) == len(replay["selected"])
            rec = dict(
                step=step,
                arm=arm,
                groups=counts,
                replay=replay,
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
                replay["hits"],
                round(rec["seconds"], 2),
                flush=True,
            )
            if step % 20 == 0:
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
        snapshot(policy, arm)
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
