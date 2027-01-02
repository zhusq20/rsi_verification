"""Generate held-out answers from frozen checkpoints. Test data is never loaded here."""

import fcntl
import json
import os
import subprocess
import sys
import time

from hidden_data import ARMS, CHECKS, OUT, read, sha


def generate(arm, s, rank, n):
    import torch
    from rollout import Policy, write

    path = OUT / "eval.jsonl"
    assert (
        sha(path)
        == json.loads((OUT / "settings.json").read_text())["hashes"][path.name]
    )
    groups = [dict(**r, examples=[]) for r in read(path)][rank::n]
    dest = OUT / "evaluation" / f"{arm}-{s}"
    policy = Policy(48, 4096, full_prefill=True)
    if s:
        state = torch.load(
            OUT / arm / f"model-{s}.pt",
            weights_only=True,
            map_location="cpu",
            mmap=True,
        )
        policy.model.load_state_dict(state, strict=True)
        del state
    for k, style in [(1, "greedy"), (4, "sample")]:
        f = dest / f"{style}-{rank}.jsonl"
        if f.exists():
            rows = read(f)
        else:
            rows = []
            for i in range(0, len(groups), 12):
                rows.extend(
                    policy.generate(
                        groups[i : i + 12],
                        k,
                        621100 + rank * 100 + i,
                        limit=2048,
                        greedy=k == 1,
                        check=i == 0 and k == 1,
                    )
                )
            write(f, rows)
        assert [(r["id"], r["slot"]) for r in rows] == [
            (q["id"], j) for q in groups for j in range(k)
        ]
    print("DONE", arm, s, rank, flush=True)


def supervise():
    root = OUT / "evaluation"
    root.mkdir(exist_ok=True)
    with (root / "lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        jobs = [("initial", 0)] + [(a, s) for s in CHECKS for a in ARMS]
        while jobs:
            for arm, s in list(jobs):
                dest = root / f"{arm}-{s}"
                if (dest / "generated").exists():
                    jobs.remove((arm, s))
                    continue
                if s and not (OUT / arm / f"step-{s}.json").exists():
                    continue
                dest.mkdir(exist_ok=True)
                print("START", arm, s, time.ctime(), flush=True)
                # Same rank layout and random streams at every evaluation including step zero.
                for attempt in range(3):
                    procs = []
                    for rank in range(4):
                        card = rank + (4 if arm == "eight" else 0)
                        with (dest / f"rank-{rank}.log").open("a") as f:
                            procs.append(
                                subprocess.Popen(
                                    [
                                        sys.executable,
                                        __file__,
                                        arm,
                                        str(s),
                                        str(rank),
                                        "4",
                                    ],
                                    env=dict(
                                        os.environ, CUDA_VISIBLE_DEVICES=str(card)
                                    ),
                                    stdout=f,
                                    stderr=subprocess.STDOUT,
                                )
                            )
                    codes = [p.wait() for p in procs]
                    if not any(codes):
                        break
                    print("RETRY", arm, s, codes, flush=True)
                    time.sleep(40)
                if any(codes):
                    raise RuntimeError(codes)
                (dest / "generated").write_text(str(time.time()))
                print("GENERATED", arm, s, time.ctime(), flush=True)
                jobs.remove((arm, s))
            if jobs:
                time.sleep(12)
        (root / "generated").write_text(str(time.time()))


if __name__ == "__main__":
    if len(sys.argv) == 1:
        supervise()
    else:
        generate(sys.argv[1], *map(int, sys.argv[2:]))
