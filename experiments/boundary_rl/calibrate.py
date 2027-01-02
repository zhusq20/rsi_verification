"""Sample the unmodified base policy on one frozen split."""

import os
from pathlib import Path
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

from pairs import ROOT, load, read, save

SPLIT = os.environ.get("CALIBRATION_SPLIT", "train")
assert SPLIT in ("train", "eval")
DEST = ROOT / ("difficulty" if SPLIT == "train" else "eval-difficulty")
EXTRA = ROOT / "difficulty" / ("extra.json" if SPLIT == "train" else "eval-extra.json")
DRAWS = 16
BASE = 93000000 if SPLIT == "train" else 94000000
SHARDS = 8
WIDTH = 8


def jobs(rank):
    qs = load(SPLIT)
    assert len(qs) == {"train": 400, "eval": 100}[SPLIT]
    assert all(q["source"] == "open-r1/codeforces" for q in qs)
    prompts = [
        dict(id=q["id"], prompt=q["prompt"], examples=[]) for q in qs[rank::SHARDS]
    ]
    for i in range(0, len(prompts), WIDTH):
        yield DEST / f"base-{rank}-{i}.jsonl", prompts[
            i : i + WIDTH
        ], BASE + rank * 10000 + i * DRAWS


def collect(rank):
    from frozen import audit, check
    from sample import sample
    from slime_hidden import SlimePolicy

    assert rank in range(SHARDS)
    DEST.mkdir(exist_ok=True)
    policy = SlimePolicy(0, 16)
    program = str(Path(__file__).with_name("worker.py"))
    try:
        with (
            subprocess.Popen(
                [os.environ["JUDGE_PY"], program, "audit"],
                text=True,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
            ) as worker,
            ThreadPoolExecutor(1) as pool,
        ):
            assert worker.stdout.readline().strip() == "READY"
            pending = None
            for path, qs, start in jobs(rank):
                if path.exists():
                    check(read(path), qs, DRAWS, start)
                    continue
                rows = sample(policy, qs, DRAWS, start)
                check(rows, qs, DRAWS, start)
                if pending:
                    pending.result()
                pending = pool.submit(audit, worker, path, rows)
            if pending:
                pending.result()
            worker.stdin.close()
            assert worker.wait(timeout=60) == 0
            save(DEST / f"complete-{rank}.json", dict(rank=rank, draws=DRAWS))
    finally:
        policy.engine.shutdown()


if __name__ == "__main__":
    collect(int(sys.argv[1]))
