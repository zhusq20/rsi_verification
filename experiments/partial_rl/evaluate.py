"""One question always has the same evaluation seeds across models."""

import sys
import time
import json
from concurrent.futures import ThreadPoolExecutor
import fcntl
from design import WORK, OUT, STEPS, load, save, SUPPORTED
from grade import start, grade


def questions():
    qs = load("audit") + load("test")
    return [dict(id=q["id"], prompt=q["prompt"], examples=[]) for q in qs]


def tasks():
    queries = questions()
    for n in range(0, len(queries), 4):
        yield n, queries[n : n + 4], 81000000 + n * 64


def part(arm, n):
    return OUT / arm / f"answers-{n:03d}.jsonl"


def check(rows, batch, seed, graded=True):
    assert [(r["id"], r["slot"], r["seed"]) for r in rows] == [
        (q["id"], i, seed + j * 64 + i) for j, q in enumerate(batch) for i in range(64)
    ]
    if graded:
        assert all(
            len(r["scores"]) == 8 and set(r["scores"]) <= set("PWTRI") for r in rows
        )


def run(arm, rank, stride):
    import torch
    from slime_hidden import SlimePolicy
    from sample import sample
    from weights import load_state
    from rollout import write

    models = ["base", *SUPPORTED]
    assert arm in models
    pool = stride == 0
    assert (pool and 0 <= rank < 9 and arm != "base") or 0 <= rank < stride
    root = OUT / arm
    root.mkdir(exist_ok=True)
    torch.cuda.set_device(0)
    port = 29910 + models.index(arm) * 10 + rank
    engine = SlimePolicy(0, 16, nccl_port=port)
    if arm != "base":
        assert (root / "complete.json").exists()
        engine.model.load_state_dict(load_state(arm, STEPS))
        engine.sync()
    judge = start("eval")

    def classify(path, rows, qs, seed):
        grade(judge, rows)
        check(rows, qs, seed)
        for r in rows:
            r["length"] = len(r.pop("tokens"))
        write(path, rows)
        print("GRADED", path.name, len(rows), time.time(), flush=True)

    todo = list(tasks()) if pool else list(tasks())[rank::stride]
    if pool and rank % 2:
        todo.reverse()
    locks = WORK / OUT.name / arm
    locks.mkdir(parents=True, exist_ok=True)
    count = 0
    with ThreadPoolExecutor(1) as ex:
        pending = None
        for n, batch, seed in todo:
            path = part(arm, n)
            if path.exists():
                check(
                    [json.loads(x) for x in path.read_text().splitlines()], batch, seed
                )
                continue
            guard = None
            if pool:
                guard = (locks / f"answers-{n}.lock").open("a")
                try:
                    fcntl.flock(guard, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    guard.close()
                    continue
                if path.is_file():
                    guard.close()
                    continue
            t = time.time()
            rows = sample(engine, batch, 64, seed)
            check(rows, batch, seed, False)
            print("SAMPLED", n, len(rows), time.time() - t, flush=True)
            if pending:
                pending.result()
            pending = ex.submit(classify, path, rows, batch, seed)
            if guard:
                pending.add_done_callback(lambda _, g=guard: g.close())
            count += len(batch)
        if pending:
            pending.result()
    if pool:
        from correction import repair

        repair(engine, judge, arm)
    judge.stdin.close()
    assert judge.wait(timeout=60) == 0
    save(
        root / f"eval-{rank}-{stride}.json",
        dict(
            arm=arm,
            rank=rank,
            stride=stride,
            questions=count if pool else sum(len(q) for _, q, _ in todo),
        ),
    )
    engine.engine.shutdown()


if __name__ == "__main__":
    run(sys.argv[1], int(sys.argv[2]), int(sys.argv[3]))
