"""Paired stochastic screen and independent audit at 0; matched audit seeds after 20 updates of schedule."""

import asyncio, os, sys, time
from io_rx import start, weights, sha, records, jsonl, STOPS, save
from freeze import CACHE


async def draw(policy, qs, offset, slots):
    from rollout import prompt
    from slime_hidden import GenerateState, Sample, generate

    args = policy.args
    state = GenerateState(args)
    assert args.rollout_temperature == 0.75 and args.rollout_max_response_len == 2048

    async def one(k, ids, i, j):
        index = 8 * (offset + i) + j
        seed = 742600000 + index
        item = Sample(
            group_index=offset + i, index=index, tokens=ids, metadata={"seed": seed}
        )
        async with state.semaphore:
            s = await generate(args, item, state.sampling_params.copy())
        tail = s.tokens[-s.response_length :]
        return dict(
            id=k,
            slot=j,
            seed=seed,
            tokens=tail,
            response=s.response,
            stopped=tail[-1] in STOPS,
        )

    tasks = []
    for i, q in enumerate(qs):
        ids = prompt(policy.tok, q)
        assert len(ids) <= 2048
        for j in slots:
            tasks.append(one(q["id"], ids, i, j))
    return await asyncio.gather(*tasks)


def run(name):
    import torch
    import torch.distributed as dist
    from slime_hidden import SlimePolicy

    assert os.environ.get("REPLAY_GPU_RUN") and torch.cuda.device_count() == 1
    torch.cuda.set_device(0)
    arm, folder, qs = start(name, __file__)
    assert name.startswith("draw_")
    slots = range(4, 8) if arm.endswith("@20") else range(8)
    bs = 128 // len(slots)
    torch.manual_seed(42)
    dist.init_process_group(
        "nccl", init_method=f"file://{CACHE}/draw-{os.getpid()}", rank=0, world_size=1
    )
    policy = SlimePolicy(
        0, 32, nccl_port=30931 + int(os.environ["CUDA_VISIBLE_DEVICES"]), seed=42
    )
    files = []
    try:
        policy.model.load_state_dict(weights(arm), strict=True)
        policy.sync()
        clock = time.monotonic()
        for b in range(0, len(qs), bs):
            dest = folder / f"batch-{b // bs:04d}.jsonl"
            if not dest.exists():
                out = policy.engine.loop.run_until_complete(
                    draw(policy, qs[b : b + bs], b, slots)
                )
                assert len(out) == len(qs[b : b + bs]) * len(slots)
                jsonl(dest, out)
            files.append(dest)
            print(
                "draw",
                arm,
                b + bs,
                len(qs),
                round(time.monotonic() - clock, 1),
                flush=True,
            )
        save(folder / "done.json", {f.name: sha(f) for f in files}, freeze=True)
    finally:
        policy.engine.shutdown()
        dist.destroy_process_group()


if __name__ == "__main__":
    run(sys.argv[1])
