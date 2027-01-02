"""Variable active rows, matching the original AdamW, checkpoint and dev pipeline."""

import os
import time
from study import (
    BATCH,
    CACHE as CACHE,
    DRAWS,
    FIRST,
    HERE as HERE,
    LAST,
    RUN as RUN,
    file,
    read,
    write,
    sha,
)
from experiments.hidden_confirm.online import (
    service as service,
    strip as strip,
    validate as validate,
    dev as dev,
    checkpoint,
    batch as original_batch,
)


def batch(policy, judge, seed, arm, step, qs, path, target, plan_hash):
    from analyze import check_batch

    assert step != 1 or path.exists(), "Missing matched release draws"
    if path.exists():
        data = read(path)
        validate(data["rows"], qs, DRAWS, seed * 1000000 + 128 * step)
        assert data["decision"]["target"] == target
    else:
        data = original_batch(
            policy, judge, seed, arm, step, qs, path, target, plan_hash
        )
    rows, d = data["rows"], data["decision"]
    check_batch(
        data,
        dict(
            groups=d["groups"],
            calls=d["calls"],
            positive=sum(r["adv"] > 0 for r in rows),
            update=dict(active=sum(r["adv"] != 0 for r in rows)),
            seed=seed,
            arm=arm,
            step=step,
            plan=plan_hash,
        ),
    )
    return data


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
            target = None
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
            assert stats["active"] == sum(r["adv"] != 0 for r in rows)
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
                active_tokens=sum(len(r["tokens"]) for r in rows if r["adv"]),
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
    write(
        root / "trained.json",
        dict(**meta, counts=counts, deficit=deficit, model_sha=sha(model)),
    )
    state.unlink(missing_ok=True)
