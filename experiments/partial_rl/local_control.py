"""Single-update controls from fresh draws at the released weights. No chaining."""

import os
import random
import time
import sys
from design import OUT, WORK, SEED, apply, load, schedule, read, save
from probes import score, pair_file, tasks_for
from metrics import output

ROOT = OUT / "local"
# E.g. AB drops random active A groups until the B count is reached.
RULES = ["A", "B", "C", "D", "AB", "CD", "CA", "DB"]


def assign_control(raw, rule, j):
    rows = [r.copy() for r in raw]
    counts = apply(rows, rule[0], j)
    active = [i for i in range(0, len(rows), 4) if rows[i]["adv"] != 0]
    assert len(active) == counts["active"]
    if len(rule) == 2:
        target = apply([r.copy() for r in raw], rule[1], j)["active"]
        # Same random priority for all four comparisons; no outcome-dependent randomization.
        order = list(range(0, len(rows), 4))
        random.Random(SEED + 1000 * j).shuffle(order)
        assert target <= len(active)
        drop = [i for i in order if i in active][target:]
        for i in drop:
            for r in rows[i : i + 4]:
                r["adv"] = 0.0
    return rows


def run():
    import torch
    import torch.distributed as dist
    from slime_hidden import SlimePolicy, policy_loss
    from sample import sample
    from grade import start, grade
    from rollout import write, read as read_rows
    from train import update

    torch.cuda.set_device(0)
    torch.manual_seed(SEED)
    dist.init_process_group(
        "nccl", init_method=f"file://{WORK}/local-{os.getpid()}", rank=0, world_size=1
    )
    policy = SlimePolicy(0, 16, nccl_port=30071)
    from correction import repair

    check = start("eval")
    repair(policy, check, "base")
    check.stdin.close()
    assert check.wait(timeout=60) == 0
    # Keep sampler frozen. Never call sync() after a temporary update.
    frozen = [p.detach().clone() for p in policy.model.parameters()]
    judge = start("train")
    tasks = dict(tasks_for(read(pair_file()), policy.tok))
    ROOT.mkdir(exist_ok=True)
    for j, batch in enumerate(schedule(load("train"))[:32], 1):
        dest = ROOT / f"step-{j}.json"
        if dest.exists():
            continue
        start_time = time.time()
        qs = [{k: q[k] for k in ("id", "prompt", "examples")} for q in batch]
        path = ROOT / f"batch-{j}.jsonl"
        if not path.exists():
            rows = sample(policy, qs, 4, 91000000 + 128 * j)
            grade(judge, rows)
            write(path, rows)
        raw = read_rows(path)
        assert [(r["id"], r["slot"], r["seed"]) for r in raw] == [
            (q["id"], i, 91000000 + 128 * j + k * 4 + i)
            for k, q in enumerate(qs)
            for i in range(4)
        ]
        probes = [
            (q["id"], {k: tasks[q["id"]][k] for k in ("F", "P")})
            for q in qs
            if q["id"] in tasks
        ]
        results = {}
        for rule in ["base", *RULES]:
            with torch.no_grad():
                torch._foreach_copy_(list(policy.model.parameters()), frozen)
            if rule == "base":
                stats = dict(active=0, norm=0.0)
                kept = []
            else:
                rows = assign_control(raw, rule, j)
                kept = [r["id"] for r in rows[::4] if r["adv"]]
                master = [torch.nn.Parameter(p.float()) for p in frozen]
                opt = torch.optim.AdamW(master, lr=1e-6, weight_decay=0.0, fused=True)
                stats = update(policy, qs, rows, master, opt, policy_loss=policy_loss)
                del opt, master
                assert stats["active"] == 4 * len(kept)
                if len(rule) == 2:
                    assert len(kept) == len(results[rule[1]]["kept"])
            results[rule] = dict(
                kept=kept, norm=stats["norm"], values=score(policy.model, probes)
            )
        save(dest, results)
        print("LOCAL", j, len(probes), time.time() - start_time, flush=True)
    judge.stdin.close()
    assert judge.wait(timeout=60) == 0
    policy.engine.shutdown()
    dist.destroy_process_group()


def report():
    import numpy as np
    from metrics import weights

    pairs = read(pair_file())
    expected = {k for k, r in pairs.items() if r["split"] == "train"}
    seen = set()
    raw = []
    steps = []
    for j in range(1, 33):
        rec = read(ROOT / f"step-{j}.json")
        keys = rec["base"]["values"]
        steps.append(dict(step=j, **{r: len(rec[r]["kept"]) for r in RULES}))
        for k in keys:
            if k in seen:
                continue
            seen.add(k)
            for metric in ["tilt", "tilt_mean"]:
                raw.append(
                    dict(
                        id=k,
                        step=j,
                        metric=metric,
                        **{
                            r: rec[r]["values"][k][metric] - keys[k][metric]
                            for r in RULES
                        },
                    )
                )
    assert seen == expected
    output(OUT / "local-effects.csv", raw)
    output(OUT / "local-groups.csv", steps)
    summary = []
    for metric in ["tilt", "tilt_mean"]:
        for r, s in [
            ("AB", "B"),
            ("CD", "D"),
            ("A", "CA"),
            ("B", "DB"),
            ("A", "B"),
            ("C", "D"),
            ("A", "C"),
            ("B", "D"),
        ]:
            d = [x for x in raw if x["metric"] == metric]
            # Bootstrap whole updates, retaining eligible questions sharing a gradient.
            idx = sorted({x["step"] for x in d})
            sizes = np.array([sum(x["step"] == i for x in d) for i in idx])
            effects = np.array(
                [sum(x[r] - x[s] for x in d if x["step"] == i) for i in idx]
            )
            w = weights(len(idx))
            lo, hi = np.quantile((w @ effects) / (w @ sizes), [0.025, 0.975])
            summary.append(
                dict(
                    metric=metric,
                    contrast=r + "-" + s,
                    tasks=len(d),
                    batches=len(idx),
                    mean=effects.sum() / sizes.sum(),
                    lo=lo,
                    hi=hi,
                )
            )
    output(OUT / "local-summary.csv", summary)


if __name__ == "__main__":
    if sys.argv[1:] != ["report"]:
        run()
    report()
