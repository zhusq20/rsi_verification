"""Full-parameter online continuation on one GPU. No audit inputs in this process."""

import fcntl
import json
import os
import shutil
import subprocess
import sys
import time
from contextlib import contextmanager

from study import (
    ARMS,
    BATCH,
    CACHE,
    CPU,
    DRAWS,
    EVAL_DRAWS,
    FIRST,
    HERE,
    LAST,
    PLAN,
    RUN,
    SEEDS,
    file,
    initial,
    read,
    sha,
    verify,
    write,
)


@contextmanager
def service(mode):
    child = subprocess.Popen(
        [CPU, "-B", str(HERE / "verifier.py"), mode],
        env=dict(os.environ, CUDA_VISIBLE_DEVICES=""),
        text=True,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
    )

    def call(req):
        print(json.dumps(req), file=child.stdin, flush=True)
        line = child.stdout.readline()
        if not line:
            raise RuntimeError(f"{mode} verifier exited {child.poll()}")
        return json.loads(line)

    try:
        assert child.stdout.readline().strip() == "READY"
        yield call
    finally:
        child.stdin.close()
        child.wait(timeout=120)
        child.stdout.close()
        assert child.returncode == 0


def strip(rows):
    return [{k: r[k] for k in ("id", "response", "stopped")} for r in rows]


def validate(rows, qs, draws, start):
    assert len(rows) == draws * len(qs)
    assert all(
        set(q) == {"id", "examples", "prompt"} and q["examples"] == [] for q in qs
    )
    for i, r in enumerate(rows):
        assert (r["id"], r["slot"], r["seed"]) == (
            qs[i // draws]["id"],
            i % draws,
            start + i,
        )
        assert 0 < len(r["tokens"]) <= 2048 and (
            r["stopped"] or len(r["tokens"]) == 2048
        )


def batch(policy, judge, seed, arm, step, qs, path, target, plan_hash):
    from sample import sample

    start = seed * 1000000 + 128 * step
    if path.exists():
        data = read(path)
        assert (data["seed"], data["arm"], data["step"], data["plan"]) == (
            seed,
            arm,
            step,
            plan_hash,
        )
        rows = data["rows"]
        validate(rows, qs, DRAWS, start)
        assert data["decision"]["target"] == target
        return data
    t = time.monotonic()
    rows = sample(policy, qs, DRAWS, start)
    validate(rows, qs, DRAWS, start)
    t1 = time.monotonic()
    decision = judge(
        dict(arm=arm, seed=seed, step=step, target=target, rows=strip(rows))
    )
    assert decision["calls"] == len(decision["trail"]) <= 128
    for row, adv, valid in zip(
        rows, decision.pop("adv"), decision.pop("valid"), strict=True
    ):
        row.update(adv=adv, size=DRAWS, valid=valid)
    data = dict(
        seed=seed,
        arm=arm,
        step=step,
        plan=plan_hash,
        rows=rows,
        decision=decision,
        sample_seconds=t1 - t,
        judge_seconds=time.monotonic() - t1,
    )
    write(path, data)
    return data


def checkpoint(path, master, opt, meta):
    import torch

    with (CACHE.parent / "replay-state.lock").open("a") as guard:
        fcntl.flock(guard, fcntl.LOCK_EX)
        tmp = path.with_suffix(".partial")
        tmp.unlink(missing_ok=True)
        if shutil.disk_usage(CACHE).free < 32 * 2**30:
            print("Using recorded steps for recovery, checkpoint space low")
            return
        torch.save(
            dict(**meta, master=[p.detach() for p in master], opt=opt.state_dict()), tmp
        )
        tmp.replace(path)


def train(policy, seed, arm, root, state, plan_hash):
    import torch
    from objective import update
    from rollout import prompt
    from slime_hidden import policy_loss

    master = [torch.nn.Parameter(p.detach().float()) for p in policy.model.parameters()]
    opt = torch.optim.AdamW(master, lr=1e-6, weight_decay=0.0, fused=True)
    last = FIRST - 1
    deficit = 0
    if state.exists():
        ck = torch.load(state, map_location="cpu", mmap=True, weights_only=True)
        assert (ck["seed"], ck["arm"], ck["plan"]) == (seed, arm, plan_hash)
        with torch.no_grad():
            for p, m, v in zip(
                policy.model.parameters(), master, ck["master"], strict=True
            ):
                m.copy_(v)
                p.copy_(m)
        opt.load_state_dict(ck["opt"])
        last, deficit = ck["step"], ck["deficit"]
        assert (
            FIRST <= last <= LAST
            and read(root / f"step-{last}.json")["deficit"] == deficit
        )
        del ck
    policy.sync()
    pool = file("train-prompts.json")
    order = file(f"order-{seed}.json")
    quotas = None
    if arm == "matched":
        ref = root.parent / "confirm4"
        finished = read(ref / "trained.json")
        assert (
            finished["plan"] == plan_hash
            and len(finished["counts"]) == LAST - FIRST + 1
        )
        quotas = finished["counts"]
    meta = dict(seed=seed, arm=arm, plan=plan_hash)
    write(
        root / f"start-{last + 1}.json",
        dict(
            **meta,
            last=last,
            time=time.time(),
            optimizer_states=len(opt.state),
            parameters=policy.n,
            gpu=os.environ["CUDA_VISIBLE_DEVICES"],
        ),
    )
    print(
        "READY",
        seed,
        arm,
        last,
        policy.n,
        "optimizer states",
        len(opt.state),
        flush=True,
    )
    with service("paid") as judge:
        for step in range(last + 1, LAST + 1):
            pos = (step - 1) * BATCH
            qs = [pool[k] for k in order[pos : pos + BATCH]]
            assert len({q["id"] for q in qs}) == BATCH
            target = None if quotas is None else quotas[step - FIRST] + deficit
            path = root / f"batch-{step}.json"
            info = root / f"step-{step}.json"
            t = time.monotonic()
            data = batch(policy, judge, seed, arm, step, qs, path, target, plan_hash)
            rows, d = data["rows"], data["decision"]
            digest = sha(path)
            if info.exists():
                assert read(info)["batch_sha"] == digest
            inputs = {q["id"]: prompt(policy.tok, q) for q in qs}
            stats = update(
                policy.model, inputs, rows, [], master, opt, policy_loss, 0.0
            )
            assert stats["active"] == d["groups"] * (4 if arm == "rotate" else 2)
            assert stats["updated"] == bool(stats["active"])
            if stats["updated"]:
                policy.sync()
            deficit = d["deficit"]
            record = dict(
                **meta,
                step=step,
                batch_sha=digest,
                update=stats,
                groups=d["groups"],
                available=d["available"],
                calls=d["calls"],
                target=target,
                deficit=deficit,
                positive=sum(r["adv"] > 0 for r in rows),
                truncated=sum(not r["stopped"] for r in rows),
                invalid=sum(not r["valid"] for r in rows),
                tokens=sum(len(r["tokens"]) for r in rows),
                seconds=time.monotonic() - t,
                end=time.time(),
                peak_gib=torch.cuda.max_memory_allocated() / 2**30,
            )
            if info.exists():
                previous = read(info)
                assert all(
                    previous[k] == v
                    for k, v in record.items()
                    if k not in ("seconds", "end", "peak_gib")
                )
                record = previous
            else:
                write(info, record)
            write(root / "progress.json", record)
            print(
                "STEP",
                seed,
                arm,
                step,
                "calls",
                d["calls"],
                "groups",
                d["groups"],
                "norm",
                stats["norm"],
                "seconds",
                round(record["seconds"], 2),
                flush=True,
            )
            if step % 20 == 0:
                checkpoint(state, master, opt, dict(**meta, step=step, deficit=deficit))
    model = root / "model.pt"
    tmp = model.with_suffix(".tmp")
    torch.save(policy.model.state_dict(), tmp)
    tmp.replace(model)
    counts = [read(root / f"step-{s}.json")["groups"] for s in range(FIRST, LAST + 1)]
    if quotas is not None:
        assert sum(counts) + deficit == sum(quotas)
    write(
        root / "trained.json",
        dict(**meta, counts=counts, deficit=deficit, model_sha=sha(model)),
    )
    state.unlink(missing_ok=True)


def dev(policy, seed, root, plan_hash):
    from sample import sample

    pool = list(file("eval-prompts.json").values())
    assert len(pool) == 93 and read(root / "trained.json")["plan"] == plan_hash
    for i in range(0, len(pool), 8):
        qs = pool[i : i + 8]
        start = seed * 1000000 + 500000 + i * EVAL_DRAWS
        path = root / f"dev-{i}.json"
        if path.exists():
            rows = read(path)
        else:
            rows = sample(policy, qs, EVAL_DRAWS, start)
            validate(rows, qs, EVAL_DRAWS, start)
            write(path, rows)
        validate(rows, qs, EVAL_DRAWS, start)
        print("DEV", seed, i + len(qs), flush=True)
    write(
        root / "generated.json",
        dict(plan=plan_hash, questions=len(pool), draws=EVAL_DRAWS),
    )


def run(seed, arm):
    assert __debug__ and os.environ["REPLAY_GPU_RUN"] and seed in SEEDS and arm in ARMS
    plan = verify()
    plan_hash = sha(PLAN)
    root = RUN / str(seed) / arm
    root.mkdir(exist_ok=True, parents=True)
    state = CACHE / f"{seed}-{arm}.pt"
    lock = state.with_suffix(".lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    if (root / "generated.json").exists():
        return
    import torch
    import torch.distributed as dist
    from slime_hidden import SlimePolicy

    gpu = int(os.environ["CUDA_VISIBLE_DEVICES"])
    assert torch.cuda.device_count() == 1
    torch.cuda.set_device(0)
    torch.manual_seed(seed)
    dist.init_process_group(
        "nccl", init_method=f"file://{CACHE}/dist-{os.getpid()}", rank=0, world_size=1
    )
    policy = SlimePolicy(0, BATCH, nccl_port=31800 + gpu, seed=seed)
    try:
        trained = (root / "trained.json").exists()
        if trained or not state.exists():
            path = root / "model.pt" if trained else initial(seed)
            digest = (
                read(root / "trained.json")["model_sha"]
                if trained
                else plan["trunks"][str(seed)]
            )
            assert sha(path) == digest
            orig = torch.load(path, map_location="cpu", mmap=True, weights_only=True)
            policy.model.load_state_dict(orig, strict=True)
            assert all(
                torch.equal(p.cpu(), orig[k])
                for k, p in policy.model.named_parameters()
            )
            del orig
        if not trained:
            train(policy, seed, arm, root, state, plan_hash)
        else:
            policy.sync()
        dev(policy, seed, root, plan_hash)
    finally:
        policy.engine.shutdown()
        dist.destroy_process_group()


if __name__ == "__main__":
    run(int(sys.argv[1]), sys.argv[2])
