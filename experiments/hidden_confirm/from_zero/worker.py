"""Start from the release weights loaded by SlimePolicy. Only this run may supply a resume state."""

import fcntl
import os
import sys
from pathlib import Path
from study import ARMS, BATCH, CACHE, FIRST, PLAN, RUN, SEEDS, read, sha, verify, write
import online


def verify_release(model, plan):
    import torch
    from safetensors import safe_open

    source = Path(os.environ["MODEL"])
    for name, digest in {**plan["weights"], **plan["metadata"]}.items():
        assert sha(source / name) == digest, name
    by_name = dict(model.named_parameters())
    index = read(source / "model.safetensors.index.json")["weight_map"]
    checked = set()
    for name in plan["weights"]:
        with safe_open(source / name, framework="pt", device="cpu") as f:
            for k, p in by_name.items():
                if index[k] == name:
                    assert torch.equal(p.detach().cpu(), f.get_tensor(k)), k
                    checked.add(k)
    assert (
        checked == by_name.keys()
        and model.lm_head.weight is model.model.embed_tokens.weight
    )
    return len(checked)


def run(seed, arm):
    assert __debug__ and os.environ["REPLAY_GPU_RUN"] and seed in SEEDS and arm in ARMS
    assert FIRST == online.FIRST == 1 and RUN == online.RUN and CACHE == online.CACHE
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
        if (root / "trained.json").exists():
            meta = read(root / "trained.json")
            path = root / "model.pt"
            assert meta["plan"] == plan_hash and sha(path) == meta["model_sha"]
            policy.model.load_state_dict(
                torch.load(path, map_location="cpu", mmap=True, weights_only=True),
                strict=True,
            )
            policy.sync()
        else:
            if not state.exists():
                n = verify_release(policy.model, plan)
                write(
                    root / "release.json",
                    dict(
                        plan=plan_hash,
                        seed=seed,
                        arm=arm,
                        step=0,
                        weights=plan["weights"],
                        verified_tensors=n,
                        parameters=policy.n,
                    ),
                    frozen=True,
                )
                print("VERIFIED release step 0", n, "tensors", flush=True)
            online.train(policy, seed, arm, root, state, plan_hash)
        online.dev(policy, seed, root, plan_hash)
    finally:
        policy.engine.shutdown()
        dist.destroy_process_group()


if __name__ == "__main__":
    run(int(sys.argv[1]), sys.argv[2])
