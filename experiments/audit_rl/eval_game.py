"""A disjoint task split, paired sampling streams, resumable chunks."""

import os
import sys
import fcntl
import json
from concurrent.futures import ThreadPoolExecutor
from game import OUT, WORK, ARMS, load, CHECKS
from eval_repair import check

from grade import start, grade

N = 8


def tasks():
    qs = [dict(id=q["id"], prompt=q["prompt"], examples=[]) for q in load("test")]
    for n in range(0, len(qs), 16):
        yield n, qs[n : n + 16], 96000000 + n * N


def main(arm, step, *, published_snapshot=False):
    import torch
    from slime_hidden import SlimePolicy
    from sample import sample
    from weights import load_state
    from rollout import write

    gpu = int(os.environ["CUDA_VISIBLE_DEVICES"])
    assert arm in ARMS and step in CHECKS
    base = OUT / arm / f"at-{step}"
    base.mkdir(exist_ok=True)
    if published_snapshot:
        # pack() publishes this metadata atomically after verifying the archive.
        assert (OUT / arm / f"model-{step}.json").is_file()
    else:
        assert (OUT / arm / "complete.json").is_file()
    torch.cuda.set_device(0)
    judge = start("eval")
    engine = SlimePolicy(0, 16, nccl_port=30571 + gpu)
    state = load_state(arm, step)
    engine.model.load_state_dict(state)
    del state
    engine.sync()

    def classify(rows, path, qs, seed, guard):
        try:
            grade(judge, rows)
            for r in rows:
                r["length"] = len(r.pop("tokens"))
            check(rows, qs, seed)
            write(path, rows)
            print("GRADED", path.name, flush=True)
        finally:
            guard.close()

    with ThreadPoolExecutor(1) as pool:
        pending = None
        for n, qs, seed in tasks():
            path = base / f"eval-{n:04d}.jsonl"
            if path.exists():
                check(
                    [json.loads(line) for line in path.read_text().splitlines()],
                    qs,
                    seed,
                )
                continue
            guard = (WORK / OUT.name / arm / f"eval-{step}-{n}.lock").open("a")
            try:
                fcntl.flock(guard, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                guard.close()
                continue
            if path.exists():
                guard.close()
                continue
            rows = sample(engine, qs, N, seed)
            if pending:
                pending.result()
            pending = pool.submit(classify, rows, path, qs, seed, guard)
        if pending:
            pending.result()
    judge.stdin.close()
    assert judge.wait(timeout=60) == 0
    engine.engine.shutdown()
    print("FINISHED")


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]))
