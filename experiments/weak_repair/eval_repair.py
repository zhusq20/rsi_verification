"""A disjoint task split, paired sampling streams, resumable chunks."""

import os
import sys
import fcntl
import json
from concurrent.futures import ThreadPoolExecutor
from protocol import OUT, WORK, START, STEPS, N, ARMS, load, read, digest
from grade import start, grade


def tasks():
    qs = [
        dict(id=q["id"], prompt=q["prompt"], examples=[])
        for q in load("test") + load("audit")
    ]
    for n in range(0, len(qs), 16):
        yield n, qs[n : n + 16], 96000000 + n * N


def check(rows, qs, seed):
    assert [(r["id"], r["seed"], r["slot"]) for r in rows] == [
        (q["id"], seed + N * j + i, i) for j, q in enumerate(qs) for i in range(N)
    ]
    assert all(
        len(r["scores"]) == 8
        and set(r["scores"]) <= set("PWRTI")
        and 0 < r["length"] <= 2048
        for r in rows
    )


def main(arm):
    import torch
    from slime_hidden import SlimePolicy
    from sample import sample
    from weights import load_state
    from rollout import write

    gpu = int(os.environ["CUDA_VISIBLE_DEVICES"])
    assert arm in "S" + ARMS
    base = OUT / arm
    assert arm == "S" or (base / "complete.json").is_file()
    torch.cuda.set_device(0)
    judge = start("eval")
    engine = SlimePolicy(0, 16, nccl_port=29571 + gpu)
    if arm == "S":
        path = START / "model-383.pt"
        assert digest(path) == read(OUT / "plan.json")["model_sha"]
        state = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    else:
        state = load_state(arm, STEPS)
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
            guard = (WORK / OUT.name / arm / f"eval-{n}.lock").open("a")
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
    main(sys.argv[1])
