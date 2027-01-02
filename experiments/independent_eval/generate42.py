"""Share only completed, paired blocks across independent workers."""

import fcntl
import os
import sys
import time

from target import PLAN, DEST, DRAWS, ARMS, SEED0, read, sha, frozen, write
from online import validate

BLOCK = 4


def blocks():
    return list(range(0, read(PLAN)["n"], BLOCK))


def path(i, arm):
    return DEST / f"{i:04d}-{arm}.json"


def verified(i, arm, qs):
    record = read(path(i, arm))
    assert record["plan"] == sha(PLAN) and record["arm"] == arm and record["i"] == i
    validate(record["rows"], qs, DRAWS, SEED0 + i * DRAWS)
    return record


def run(device):
    import torch

    assert device in ("cpu", "gpu")
    panel = frozen("prompts.json")
    jobs = blocks()
    engines = {}
    if device == "gpu":
        jobs.reverse()
        import torch.distributed as dist
        from slime_hidden import SlimePolicy
        from sample import sample
        from cpu_decode import PATH

        gpu = int(os.environ["CUDA_VISIBLE_DEVICES"])
        assert os.environ["REPLAY_GPU_RUN"] and torch.cuda.device_count() == 1
        torch.cuda.set_device(0)
        torch.manual_seed(42)
        dist.init_process_group(
            "nccl",
            init_method=f"file://{PATH}/dist-{os.getpid()}",
            rank=0,
            world_size=1,
        )
        policy = SlimePolicy(0, 32, nccl_port=32210 + gpu, seed=42)
        for arm in ARMS:
            checkpoint = PATH / (arm + ".pt")
            assert sha(checkpoint) == read(PLAN)["models"][arm]
            engines[arm] = torch.load(
                checkpoint, map_location="cpu", mmap=True, weights_only=True
            )
    else:
        assert os.environ.get("CUDA_VISIBLE_DEVICES") == ""
        from cpu_decode import Engine

        with torch.inference_mode():
            for arm in ARMS:
                engines[arm] = Engine(arm)
    try:
        for i in jobs:
            with (DEST / f"{i:04d}.lock").open("a") as lock:
                try:
                    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    continue
                qs = panel[i : i + BLOCK]
                existing = {
                    a: verified(i, a, qs)["device"] for a in ARMS if path(i, a).exists()
                }
                if existing and set(existing.values()) != {device}:
                    continue
                for arm in ARMS if i // BLOCK % 2 == 0 else ARMS[::-1]:
                    if arm in existing:
                        continue
                    start = time.time()
                    print(time.ctime(), "start", i, arm, device, flush=True)
                    if device == "cpu":
                        with torch.inference_mode():
                            rows = engines[arm].generate(qs, i)
                    else:
                        policy.model.load_state_dict(engines[arm], strict=True)
                        policy.sync()
                        rows = sample(policy, qs, DRAWS, SEED0 + i * DRAWS)
                    validate(rows, qs, DRAWS, SEED0 + i * DRAWS)
                    write(
                        path(i, arm),
                        dict(
                            plan=sha(PLAN),
                            i=i,
                            arm=arm,
                            device=device,
                            rows=rows,
                            seconds=time.time() - start,
                        ),
                        frozen=True,
                    )
                    print(time.ctime(), "done", i, arm, len(rows), flush=True)
    finally:
        if device == "gpu":
            policy.engine.shutdown()
            dist.destroy_process_group()


if __name__ == "__main__":
    run(sys.argv[1])
