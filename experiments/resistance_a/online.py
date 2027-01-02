"""Fresh optimizer per copy. Identical GRPO training except for the single test paid."""

import fcntl
import os
import sys
from experiments.hidden_confirm import online as engine
from study import (
    CHECKS,
    FIRST,
    LAST,
    CACHE,
    RUN,
    P0,
    BATCH,
    file,
    job_spec,
    read,
    sha,
    source,
    verify,
    write,
)


def chunks(seed, mode):
    assert mode in ("panel", "dev")
    name, count, offset = (
        ("train", 4, 700000) if mode == "panel" else ("eval", 16, 500000)
    )
    pool = list(file(f"{name}-prompts.json").values())
    size = 128 // count
    for i in range(0, len(pool), size):
        yield i, pool[i : i + size], count, seed * 1000000 + offset + i * count


def snapshot(policy, seed, root, t):
    from sample import sample

    assert t in CHECKS
    for mode in ("panel",) if t == 0 else ("panel", "dev"):
        for i, qs, count, start in chunks(seed, mode):
            dest = root / f"{mode}-{t}-{i}.json"
            if dest.exists():
                rows = read(dest)
            else:
                rows = sample(policy, qs, count, start)
                engine.validate(rows, qs, count, start)
                write(dest, rows)
            engine.validate(rows, qs, count, start)
            print("EVAL", t, mode, i + len(qs), flush=True)


def run(seed, arm):
    import torch
    import torch.distributed as dist
    from slime_hidden import SlimePolicy

    verify()
    job = job_spec(seed, arm)
    root = RUN / str(seed) / arm
    assert read(root / "job.json") == job
    plan = sha(root / "job.json")
    os.environ["RESISTANCE_SIDE"] = job["side"]
    assert os.environ["REPLAY_GPU_RUN"] and torch.cuda.device_count() == 1
    assert engine.FIRST == FIRST and engine.LAST == LAST and engine.RUN == RUN
    lock = (CACHE / f"{seed}-{arm}.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    if (root / "generated.json").exists():
        return
    gpu = int(os.environ["CUDA_VISIBLE_DEVICES"])
    state = CACHE / f"{seed}-{arm}.pt"
    torch.cuda.set_device(0)
    torch.manual_seed(seed)
    dist.init_process_group(
        "nccl", init_method=f"file://{CACHE}/dist-{os.getpid()}", rank=0, world_size=1
    )
    policy = SlimePolicy(0, BATCH, nccl_port=31800 + gpu, seed=seed)
    try:
        trained = (root / "trained.json").exists()
        if trained or not state.exists():
            path = (
                root / "model.pt"
                if trained
                else source(seed, job["history"]) / "model.pt"
            )
            expected = (
                read(root / "trained.json")["model_sha"]
                if trained
                else job["model_sha"]
            )
            assert sha(path) == expected
            raw = torch.load(path, map_location="cpu", mmap=True, weights_only=True)
            policy.model.load_state_dict(raw, strict=True)
            assert all(
                torch.equal(p.cpu(), raw[k]) for k, p in policy.model.named_parameters()
            )
            del raw
        if not trained:
            original = engine.batch

            def evaluated(policy, judge, s, a, step, qs, path, target, plan_hash):
                t = step - FIRST
                if t in CHECKS:
                    snapshot(policy, s, root, t)
                data = original(policy, judge, s, a, step, qs, path, target, plan_hash)
                assert data["decision"]["side"] == job["side"]
                return data

            engine.batch = evaluated
            # During P0, recover via recorded steps without competing for
            # the rolling-state writer or its temporary space in /dev/shm.
            if not (P0 / "RESULTS_zh.md").exists():
                engine.checkpoint = lambda *args: None
            engine.train(policy, seed, "rotate", root, state, plan)
        else:
            policy.sync()
        assert read(root / "trained.json")["plan"] == plan
        snapshot(policy, seed, root, 80)
        write(root / "generated.json", dict(plan=plan, checks=list(CHECKS)))
    finally:
        policy.engine.shutdown()
        dist.destroy_process_group()


if __name__ == "__main__":
    run(int(sys.argv[1]), sys.argv[2])
