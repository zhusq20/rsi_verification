"""Fresh draws from one final model, evaluated on every original example."""

import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from pairs import DRAWS, ROOT, load, save
from rollout import read, write
from sample import sample


def chunks(rank, seed):
    for split in ("eval", "train"):
        count = DRAWS[split]
        qs = [dict(id=q["id"], prompt=q["prompt"], examples=[]) for q in load(split)][
            rank::2
        ]
        offset = (
            seed * 1000000 + 600000 + rank * 10000 + (5000 if split == "train" else 0)
        )
        for i in range(0, len(qs), 16):
            yield f"{split}-{rank}-{i}.jsonl", qs[i : i + 16], count, offset + i * count


def check(rows, qs, count, start):
    assert [(r["id"], r["slot"], r["seed"]) for r in rows] == [
        (q["id"], s, start + i * count + s)
        for i, q in enumerate(qs)
        for s in range(count)
    ]


def audit(worker, path, rows):
    req = [{k: r[k] for k in ("id", "stopped", "response")} for r in rows]
    worker.stdin.write(json.dumps(req) + "\n")
    worker.stdin.flush()
    for row, statuses in zip(rows, json.loads(worker.stdout.readline()), strict=True):
        row["statuses"] = statuses
        row["length"] = len(row.pop("tokens"))
    write(path, rows)
    print("AUDITED", path, len(rows))


def evaluate(policy, root, rank, seed):
    dest = root / "evaluation"
    dest.mkdir(exist_ok=True)
    with (
        subprocess.Popen(
            [
                os.environ["JUDGE_PY"],
                str(Path(__file__).with_name("worker.py")),
                "audit",
            ],
            text=True,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
        ) as worker,
        ThreadPoolExecutor(1) as ex,
    ):
        assert worker.stdout.readline().strip() == "READY"
        job = None
        total = 0
        for name, qs, count, start in chunks(rank, seed):
            path = dest / name
            if path.exists():
                check(read(path), qs, count, start)
            else:
                rows = sample(policy, qs, count, start)
                check(rows, qs, count, start)
                if job:
                    job.result()
                job = ex.submit(audit, worker, path, rows)
            total += len(qs) * count
        if job:
            job.result()
        worker.stdin.close()
        assert worker.wait(timeout=60) == 0
    save(dest / f"complete-{rank}.json", dict(count=total))
    print("EVALUATED", rank, total)


if __name__ == "__main__":
    import torch
    from slime_hidden import SlimePolicy

    seed, arm, rank = int(sys.argv[1]), sys.argv[2], int(sys.argv[3])
    root = ROOT / str(seed) / arm
    assert (root / "trained.json").exists() and rank in (0, 1)
    policy = SlimePolicy(0, 16)
    policy.model.load_state_dict(
        torch.load(root / "model.pt", weights_only=True, map_location="cpu", mmap=True)
    )
    policy.sync()
    evaluate(policy, root, rank, seed)
