"""Pair two fresh draws at each logged zero-reward event. Only the logged S batch is optimized."""

import argparse
import json
import os
import subprocess
import time

from freeze import CACHE, OUT, HERE, P0, PLAN, PREFIX, SEED, batch, load, present
from local_update import raw_hash
from selection import (
    DRAWS,
    FIRST,
    LAST,
    STOPS,
    STATUSES,
    key,
    jsonl,
    read,
    records,
    save,
    sha,
    opportunities,
    validate,
)

FOLDER = OUT / "resample/S"
DESIGN = HERE / "protocol/RESAMPLE_zh.md"
STREAM = 742_000_000
MODES = ("repeat", "omit")
FOLLOWUP = OUT / "resample/fresh"
FRESH_DESIGN = HERE / "protocol/RESAMPLE_REPEAT_zh.md"
FRESH_STREAMS = (842_000_000, 942_000_000, 1_042_000_000)
FRESH_MODES = (*MODES, "input")
SECOND = OUT / "resample/second"
SECOND_DESIGN = HERE / "protocol/SECOND_EXAMPLE_zh.md"
SECOND_MODES = ("advice", "both", "both_advice")
ADVICE = "Solve the problem for every valid input. Do not hard-code the examples or their outputs."


def jobs(step, fresh, second=False):
    assert not (fresh and second)
    if not (fresh or second):
        return [(m, m, STREAM) for m in (MODES if step % 2 else MODES[::-1])]
    modes = SECOND_MODES if second else FRESH_MODES
    result = []
    for j, base in enumerate(FRESH_STREAMS):
        i = (step + j) % len(modes)
        for mode in modes[i:] + modes[:i]:
            result.append((f"stream{j + 1}-{mode}", mode, base))
    return result


def make_queries(pool, triggers, mode):
    assert mode in (*FRESH_MODES, *SECOND_MODES)
    results = []
    for ident, show in triggers:
        item = present(pool[ident], show, show)
        if mode == "omit":
            assert item["prompt"].startswith(pool[ident]["body"] + "\n\nExample\n\n")
            item.update(prompt=pool[ident]["body"], examples=[])
        elif mode == "input":
            q = pool[ident]
            x, y = q["pair"][show]
            display = q["body"] + "\n\nExample\n\nInput\n\n" + x.strip("\r\n")
            assert item["prompt"] == display + "\n\nOutput\n\n" + y.strip("\r\n")
            item.update(prompt=display, examples=[])
        elif mode in SECOND_MODES:
            q = pool[ident]
            if mode in ("both", "both_advice"):
                other = present(q, 1 - show, 1 - show)
                assert other["prompt"].startswith(q["body"] + "\n\nExample\n\n")
                item["prompt"] += other["prompt"][len(q["body"]) :]
                item["examples"].extend(other["examples"])
            if mode in ("advice", "both_advice"):
                item["prompt"] += "\n\n" + ADVICE
        assert not item["hidden"]
        results.append(item)
    return results


def verify(rs, step, triggers, mode, stream=STREAM):
    assert len(rs) == DRAWS * len(triggers)
    for i, r in enumerate(rs):
        assert key(r) == triggers[i // DRAWS]
        assert r["mode"] == mode and r["slot"] == i % DRAWS
        assert r["seed"] == stream + step * 128 + i
        assert 0 < len(r["tokens"]) <= 2048
        assert r["stopped"] == (r["tokens"][-1] in STOPS) and set(
            r["tokens"][:-1]
        ).isdisjoint(STOPS)
        assert len(r["tests"]) == 2 and set(r["tests"]) <= STATUSES
        if "invalid" in r["tests"] or not r["stopped"]:
            assert r["tests"] == ["invalid", "invalid"]
        if not r["stopped"]:
            assert len(r["tokens"]) == 2048


def generate(
    policy,
    judge,
    step,
    mode,
    triggers,
    pool,
    *,
    stream=STREAM,
    folder=FOLDER,
    name=None,
):
    from sample import sample

    path = folder / f"{name or mode}-{step}.jsonl"
    if not path.exists():
        qs = make_queries(pool, triggers, mode)
        rs = sample(policy, qs, DRAWS, stream + 128 * step) if qs else []
        for i, r in enumerate(rs):
            r.update(mode=mode, show=triggers[i // DRAWS][1])
        request = [{k: r[k] for k in ("id", "show", "stopped", "response")} for r in rs]
        print(json.dumps(request), file=judge.stdin, flush=True)
        for r, tests in zip(rs, json.loads(judge.stdout.readline()), strict=True):
            r["tests"] = tests
        verify(rs, step, triggers, mode, stream)
        jsonl(path, rs)
    rs = records(path)
    verify(rs, step, triggers, mode, stream)
    return sha(path)


def run(fresh=False, second=False):
    assert not (fresh and second)
    folder, design = (FOLLOWUP, FRESH_DESIGN) if fresh else (FOLDER, DESIGN)
    if second:
        folder, design = SECOND, SECOND_DESIGN
    assert (
        os.environ["REPLAY_GPU_RUN"]
        and os.environ["CUDA_VISIBLE_DEVICES"].isdigit()
        and SEED == 42
    )
    import torch
    import torch.distributed as dist
    from objective import update
    from rollout import prompt
    from slime_hidden import SlimePolicy, policy_loss
    from weights import restore

    assert read(OUT / "S/complete.json")["step"] == LAST
    plan, pool, schedule, bank = load()
    assert os.environ["FLASH_ATTENTION_DETERMINISTIC"] == "1"
    folder.mkdir(exist_ok=True, parents=True)
    save(
        folder / "design.json",
        dict(
            protocol=sha(design),
            plan=sha(PLAN),
            stream=list(FRESH_STREAMS) if fresh or second else STREAM,
        ),
        freeze=True,
    )
    torch.cuda.set_device(0)
    assert torch.cuda.device_count() == 1
    torch.manual_seed(SEED)
    dist.init_process_group(
        "nccl",
        init_method=f"file://{CACHE}/resample-{os.getpid()}",
        rank=0,
        world_size=1,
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
        nccl_port=31701 + int(os.environ["CUDA_VISIBLE_DEVICES"]),
        seed=SEED,
    )
    steps = []
    n, covered = 0, 0
    try:
        initial = restore("A", FIRST - 1, source=PREFIX)
        policy.model.load_state_dict(initial, strict=True)
        del initial
        master = [
            torch.nn.Parameter(p.detach().float()) for p in policy.model.parameters()
        ]
        opt = torch.optim.AdamW(master, lr=plan["lr"], weight_decay=0.0, fused=True)
        for step in range(FIRST, LAST + 1):
            t = time.monotonic()
            orig = OUT / "S" / f"batch-{step}.jsonl"
            prior = read(OUT / "S" / f"step-{step}.json")
            assert prior["batch_sha"] == sha(orig)
            rows = records(orig)
            qs = batch(schedule, step)
            validate(rows, qs, SEED, step)
            triggers = opportunities(rows)
            assert len(triggers) == prior["groups"]["stalled"]
            n += len(triggers)
            covered += sum(k in bank for k in triggers)
            step_jobs = jobs(step, fresh, second)
            if any(
                not (folder / f"{name}-{step}.jsonl").exists()
                for name, _, _ in step_jobs
            ):
                policy.sync()
            draws = {}
            for name, mode, base in step_jobs:
                draws[name] = generate(
                    policy,
                    judge,
                    step,
                    mode,
                    triggers,
                    pool,
                    stream=base,
                    folder=folder,
                    name=name,
                )
            inputs = {
                k: prompt(policy.tok, present(pool[k], j, j)) for k, j in map(key, qs)
            }
            stats = update(
                policy.model,
                inputs,
                rows,
                [],
                master,
                opt,
                policy_loss,
                plan["replay_weight"],
            )
            assert (
                stats["norm"] == prior["update"]["norm"]
                and stats["active"] == prior["update"]["active"]
            ), (step, stats, prior["update"])
            info = dict(
                step=step,
                observations=len(triggers),
                batch=prior["batch_sha"],
                draws=draws,
                norm=stats["norm"],
            )
            steps.append(info)
            save(folder / f"step-{step}.json", info, freeze=True)
            print(
                "RESAMPLE", step, n, covered, round(time.monotonic() - t, 2), flush=True
            )
        meta = read(OUT / "S" / f"model-{LAST}.json")
        actual = raw_hash(policy.model, meta)
        assert n == 905 and covered == 127 and actual == meta["raw"], (
            n,
            covered,
            actual,
        )
    finally:
        judge.stdin.close()
        judge.wait(timeout=60)
        policy.engine.shutdown()
        dist.destroy_process_group()
    assert judge.returncode == 0
    save(
        folder / "summary.json",
        dict(
            exact=True,
            online_hash=meta["raw"],
            restored_hash=actual,
            triggers=n,
            covered=covered,
            steps=steps,
            protocol=sha(design),
            plan=sha(PLAN),
        ),
        freeze=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--fresh", action="store_true")
    mode.add_argument("--second", action="store_true")
    args = parser.parse_args()
    run(args.fresh, args.second)
