"""Recover the state before P1 from saved A rollouts. Never overwrite the source."""

import hashlib
import os
from pathlib import Path
from types import SimpleNamespace
import time
import torch
import torch.distributed as dist
from transformers import AutoModelForCausalLM, AutoTokenizer
from design import load, read, save, apply, schedule, sample_start, OUT, SEED
from p1_inventory import SOURCE, rows
from train import update
from slime_hidden import policy_loss

DEST = Path(os.environ["P1_DIR"])
CACHE = Path(os.environ["P1_CACHE"])


def setup():
    assert OUT == SOURCE and SEED == 42 and DEST != SOURCE
    assert torch.cuda.device_count() == 1
    os.environ["FLASH_ATTENTION_DETERMINISTIC"] = "1"
    torch.cuda.set_device(0)
    torch.manual_seed(SEED)
    torch.cuda.set_per_process_memory_fraction(0.26)
    dist.init_process_group(
        "nccl", init_method=f"file://{CACHE}/rdz-{os.getpid()}", rank=0, world_size=1
    )
    model = AutoModelForCausalLM.from_pretrained(
        os.environ["MODEL"],
        dtype=torch.bfloat16,
        attn_implementation="flash_attention_2",
        device_map={"": 0},
    ).eval()
    tok = AutoTokenizer.from_pretrained(os.environ["MODEL"])
    assert sum(p.numel() for p in model.parameters()) == 1720574976
    master = [torch.nn.Parameter(p.detach().float()) for p in model.parameters()]
    opt = torch.optim.AdamW(master, lr=1e-6, weight_decay=0.0, fused=True)
    return SimpleNamespace(model=model, tok=tok), master, opt


def batch(step, qs):
    raw = rows(SOURCE / f"A/batch-{step}.jsonl")
    assert [(r["id"], r["slot"], r["seed"]) for r in raw] == [
        (q["id"], i, sample_start(step) + 4 * j + i)
        for j, q in enumerate(qs)
        for i in range(4)
    ]
    ref = read(SOURCE / f"A/step-{step}.json")
    orig = [(r["reward"], r["adv"]) for r in raw]
    assert apply(raw, "A", step) == ref["groups"]
    assert orig == [(r["reward"], r["adv"]) for r in raw]
    return raw, ref["update"]


def model_digest(model):
    meta = read(SOURCE / "A/model-32.json")
    weights = model.state_dict()
    h = hashlib.sha256()
    for k in meta["names"]:
        h.update(weights[k].cpu().contiguous().view(torch.int16).numpy())
    return h.hexdigest()


def take_step(policy, qs, raw, master, opt):
    # Stage Adam moments in host memory for long sequences, outside the gradient computation.
    long = any(r["adv"] and len(r["tokens"]) > 1150 for r in raw)
    if not long:
        return update(policy, qs, raw, master, opt, policy_loss=policy_loss)

    def move(device):
        for state in opt.state.values():
            state["exp_avg"] = state["exp_avg"].to(device)

    move("cpu")

    def restore(*args):
        move("cuda")

    hook = opt.register_step_pre_hook(restore)
    try:
        return update(policy, qs, raw, master, opt, policy_loss=policy_loss)
    finally:
        hook.remove()


def run():
    start = time.monotonic()
    assert not (CACHE / "s32.pt").exists()
    policy, master, opt = setup()
    trace = []
    for step, qs in enumerate(schedule(load("train"))[:32], 1):
        raw, ref = batch(step, qs)
        stats = take_step(policy, qs, raw, master, opt)
        assert stats["active"] == ref["active"] and stats["updated"] == ref["updated"]
        trace.append(dict(step=step, ref=ref, observed=stats))
        print(
            step,
            stats["norm"],
            ref["norm"],
            stats == ref,
            round(time.monotonic() - start, 2),
            flush=True,
        )
    digest = model_digest(policy.model)
    expected = read(SOURCE / "A/model-32.json")["raw"]
    steps = {int(s["step"].item()) for s in opt.state.values()}
    assert steps == {sum(t["observed"]["updated"] for t in trace)}
    info = dict(
        digest=digest,
        expected=expected,
        steps=steps.pop(),
        trace=trace,
        seconds=time.monotonic() - start,
        peak_allocated=torch.cuda.max_memory_allocated(),
        peak_reserved=torch.cuda.max_memory_reserved(),
        device=torch.cuda.get_device_name(),
        torch=str(torch.__version__),
    )
    save(DEST / "replay.json", info)
    print("digest", digest, expected, flush=True)
    print("historical_match", digest == expected)
    torch.save(
        dict(
            master=[p.detach() for p in master],
            opt=opt.state_dict(),
            digest=digest,
            cpu_rng=torch.get_rng_state(),
            gpu_rng=torch.cuda.get_rng_state(),
        ),
        CACHE / "s32.tmp",
    )
    (CACHE / "s32.tmp").replace(CACHE / "s32.pt")


if __name__ == "__main__":
    try:
        run()
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()
