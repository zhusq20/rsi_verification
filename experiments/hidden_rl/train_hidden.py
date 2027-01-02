"""Independent full-parameter training. No shared generation or model-based judge."""

import datetime
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import torch
import torch.distributed as dist
from hidden_data import CHECKS, OUT, SEED, STEPS, order, sha
from plan import assign
from rollout import Policy, write
from train import atomic, save, update


def pay(qs, rows, step, worker):
    assert all(
        set(q) == {"id", "prompt", "examples"} and q["examples"] == [] for q in qs
    )
    assert [(r["id"], r["slot"]) for r in rows] == [
        (q["id"], i) for q in qs for i in range(4)
    ]
    req = [{k: r[k] for k in ("id", "response", "stopped")} for r in rows]
    worker.stdin.write(json.dumps(req) + "\n")
    worker.stdin.flush()
    result = json.loads(worker.stdout.readline())
    for r, s in zip(rows, result, strict=True):
        assert s in ["pass", "wrong", "runtime", "timeout", "invalid"]
        r.update(status=s, valid=s != "invalid", W=s == "pass", T=s == "pass")
    assign(rows, "T", SEED, step)
    for r in rows:
        assert r["reward"] == int(r.pop("W")) == int(r.pop("T"))


def main(arm, slime=False):
    assert arm in ("single", "eight")
    rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(rank)
    dist.init_process_group("nccl", timeout=datetime.timedelta(minutes=25))
    dp = dist.get_world_size()
    assert dp in ((4, 8) if slime else (4,))
    width = 32 // dp
    bench = int(os.getenv("BENCH_STEPS", "0")) if slime else 0
    assert 0 <= bench < STEPS and not (bench and os.getenv("RESUME") == "1")
    assert rank == dist.get_rank()
    loss_fn = None
    data = order()
    worker = subprocess.Popen(
        [
            os.environ["JUDGE_PY"] if slime else sys.executable,
            str(Path(__file__).with_name("paid_worker.py")),
            arm,
        ],
        text=True,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
    )
    assert worker.stdout.readline().strip() == "READY"
    folder = OUT / arm
    folder.mkdir(exist_ok=True)
    state = Path(os.environ["WORK"]) / f"{OUT.name}-{arm}-{SEED}.pt"
    plan = dict(
        arm=arm,
        seed=SEED,
        source=os.environ["MODEL"],
        model="Qwen3-1.7B",
        settings_sha256=sha(OUT / "settings.json"),
        steps=STEPS,
        batch=32,
        answers_per_task=4,
        lr=1e-6,
        temperature=0.75,
        limit=2048,
        algorithm="full GRPO",
        judge="hidden",
        tests=1 if arm == "single" else 8,
        checkpoints=CHECKS,
    )
    torch.manual_seed(SEED)
    if slime:
        from slime_hidden import SlimePolicy, policy_loss

        policy = SlimePolicy(rank, width)
        loss_fn = policy_loss
    else:
        policy = Policy(32, 4096, full_prefill=True)
    master = [torch.nn.Parameter(p.detach().float()) for p in policy.model.parameters()]
    opt = torch.optim.AdamW(master, lr=plan["lr"], weight_decay=0.0, fused=True)
    start = 1
    if os.getenv("RESUME") == "1":
        obj = torch.load(state, map_location="cpu", mmap=True, weights_only=True)
        assert obj["plan"] == plan and obj["step"] < STEPS
        if slime:
            assert (
                obj["step"]
                == json.loads((folder / "progress.json").read_text())["step"]
            )
            assert len(obj["opt"]["state"]) == len(master)
            assert not (folder / f"step-{obj['step'] + 1}.json").exists()
        with torch.no_grad():
            for p, m, t in zip(
                policy.model.parameters(), master, obj["master"], strict=True
            ):
                assert m.shape == t.shape and t.dtype == torch.float32
                m.copy_(t)
                p.copy_(m)
        opt.load_state_dict(obj["opt"])
        start = obj["step"] + 1
        del obj
    else:
        if state.exists() or (folder / "progress.json").exists() or opt.state:
            raise RuntimeError("Refusing to mix runs")
    if slime:
        policy.sync()
        if rank == 0:
            atomic(
                folder / f"engine-{start}.json",
                dict(
                    backend="slime-0.2.4+sglang-0.5.5",
                    dp=dp,
                    benchmark_steps=bench,
                    first_step=start,
                    seed_rule="42000000 + 128 * step + answer_index",
                    restored_optimizer_states=len(opt.state),
                ),
            )
    if rank == 0:
        atomic(
            folder / f"start-{start}.json",
            dict(initial_step=start - 1, optimizer_states=len(opt.state), **plan),
        )
    dist.barrier(device_ids=[rank])
    print("READY", rank, arm, start)
    for step in range(start, (bench or STEPS) + 1):
        t = time.time()
        pos = (step - 1) * 32 + rank * width
        qs = data[pos : pos + width]
        if slime:
            rows, generation = policy.rollout(qs, step, rank * width, worker)
        else:
            rows = policy.generate(
                qs, 4, SEED * 1000000 + step * 100 + rank, check=step == 1
            )
            generation = time.time() - t
            pay(qs, rows, step, worker)
        if dp == 4:
            write(folder / f"paid-{step}-{rank}.jsonl", rows)
        else:
            # Keep the four on-disk shards expected by audit.py.
            shards = [None] * dp if rank == 0 else None
            dist.gather_object(rows, shards, dst=0)
            if rank == 0:
                for i in range(4):
                    write(
                        folder / f"paid-{step}-{i}.jsonl",
                        shards[2 * i] + shards[2 * i + 1],
                    )
        scored = time.time() - t
        result = update(policy, qs, rows, master, opt, policy_loss=loss_fn)
        if slime:
            sync_start = time.time()
            if result["updated"]:
                policy.sync()
            times = torch.tensor(
                [
                    generation,
                    scored,
                    time.time() - sync_start,
                    max(len(r["tokens"]) for r in rows),
                ],
                device="cuda",
            )
            dist.all_reduce(times, op=dist.ReduceOp.MAX)
            generation, scored, sync_s, maxlen = times.tolist()
            result.update(
                dp=dp,
                backend="slime+sglang",
                weight_sync_s=round(sync_s, 3),
                maxlen=int(maxlen),
            )
        values = torch.tensor(
            [
                len(rows),
                sum(r["reward"] for r in rows),
                sum(not r["valid"] for r in rows),
                sum(len(r["tokens"]) for r in rows),
                sum(r["adv"] > 0 for r in rows),
            ],
            device="cuda",
        )
        dist.all_reduce(values)
        if rank == 0:
            result.update(
                zip(
                    ("answers", "rewarded", "invalid", "generated", "positive"),
                    values.tolist(),
                    strict=True,
                )
            )
            result.update(
                arm=arm,
                step=step,
                parameters=policy.n,
                generation_s=round(generation, 2),
                sampling_and_scoring_s=round(scored, 2),
                compute_s=round(time.time() - t, 2),
                peak_GiB=round(torch.cuda.max_memory_allocated() / 2**30, 2),
            )
            assert result["answers"] == 128
            if not bench and step in CHECKS:
                save(
                    folder / f"model-{step}.pt",
                    lambda p: torch.save(policy.model.state_dict(), p),
                )
            if not bench and (step in (1, STEPS) or step % 20 == 0):
                save(
                    state,
                    lambda p: torch.save(
                        dict(
                            plan=plan,
                            master=[m.detach() for m in master],
                            opt=opt.state_dict(),
                            step=step,
                        ),
                        p,
                    ),
                )
            result.update(elapsed_s=round(time.time() - t, 2), end=time.time())
            print("STEP", json.dumps(result))
            atomic(folder / f"step-{step}.json", result)
            atomic(folder / "progress.json", result)
        dist.barrier()
    if rank == 0:
        if bench:
            atomic(folder / "benchmark.json", dict(step=bench, dp=dp, **plan))
        else:
            atomic(folder / "complete.json", dict(step=STEPS, **plan))
    worker.stdin.close()
    assert worker.wait(timeout=60) == 0
    dist.destroy_process_group()


if __name__ == "__main__":
    assert sys.argv[2:] in ([], ["--slime"])
    main(sys.argv[1], slime=bool(sys.argv[2:]))
