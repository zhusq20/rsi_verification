"""Summarize rank-max rollout times, actual slot lifetimes and checkpoint overhead."""

import json
import os
import statistics
from pathlib import Path

from hidden_data import ARMS, OUT, read


def steps(root, arm):
    batches = []
    for line in (root / (arm + ".log")).read_text().splitlines():
        if line.startswith("rollout 32 ") and len(line.split()) == 5:
            batches.append(line.split())
        if line.startswith("STEP "):
            d = json.loads(line[5:])
            if d.get("backend") == "slime+sglang" and "maxlen" in d:
                d["longest"] = d["generation_s"]
            elif len(batches) == 4:
                d.update(
                    longest=max(float(r[-1]) for r in batches),
                    maxlen=max(int(r[2]) for r in batches),
                )
            batches = []
            yield d


def summary(root, arm, start, last):
    rows = [
        d for d in steps(root, arm) if start <= d["step"] <= last and "longest" in d
    ]
    if not rows:
        return {}
    compute = sum(d["compute_s"] for d in rows)
    rollout = sum(d["longest"] for d in rows)
    return dict(
        arm=arm,
        start=start,
        last=last,
        n=len(rows),
        mean_step=compute / len(rows),
        gen=rollout / len(rows),
        gen_share=rollout / compute,
        mean_length=sum(d["generated"] for d in rows) / len(rows) / 128,
        cap=sum(d["maxlen"] == 2048 for d in rows),
        saving=sum(d["elapsed_s"] - d["compute_s"] for d in rows) / len(rows),
    )


def tail_stats(a, last):
    lengths = []
    windows = []
    caps = {c: [] for c in [1024, 1536]}
    all_busy = 0
    for s in range(1, last + 1):
        groups = []
        for rank in range(4):
            rows = read(OUT / a / f"paid-{s}-{rank}.jsonl")
            assert len(rows) == 32
            for c, v in caps.items():
                v.extend(r for r in rows if len(r["tokens"]) > c and r["stopped"])
            ls = sorted((len(r["tokens"]) + 15) // 16 * 16 for r in rows)
            lengths.extend(len(r["tokens"]) for r in rows)
            groups.append(ls)
            all_busy += 32 * ls[-1]
        bound = max(group[-1] for group in groups)
        # All ranks bound by this maximum spend at least this many positions with <=8 lives.
        slowest_start = max(group[-9] for group in groups)
        windows.append((bound, bound - slowest_start))
    return dict(
        arm=a,
        n=len(lengths),
        avg=statistics.mean(lengths),
        p50=statistics.median(lengths),
        slot_fraction=sum(lengths) / all_busy,
        tail_fraction=sum(r[1] for r in windows) / sum(r[0] for r in windows),
        hit_cap=lengths.count(2048),
        caps={
            k: dict(
                stopped=len(v),
                paid=sum(x["reward"] for x in v),
                pos=sum(x["adv"] > 0 for x in v),
            )
            for k, v in caps.items()
        },
    )


if __name__ == "__main__":
    prior = Path(os.environ["PAIRS"])
    for arm in (*ARMS, "matched", "independent"):
        root = OUT if arm in ARMS else prior
        print(json.dumps(summary(root, arm, 2, 10)))
        if arm in ARMS:
            print(json.dumps(summary(root, arm, 2, 16)))
            print(json.dumps(tail_stats(arm, 16)))
        else:
            print(json.dumps(summary(root, arm, 301, 400)))
