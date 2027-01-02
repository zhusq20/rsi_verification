"""Independent CPU-only audit. Never send results to the training jobs."""

import json
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from batch_judge import private_runner
from paid_worker import extract
from pairs import ROOT, SEEDS, ARMS, BATCH, load, read, save, schedule, sha

DEST = ROOT / "speed"
N_STEPS = 400
SAMPLES = 4
CODES = {"pass": "P", "wrong": "W", "runtime": "R", "timeout": "T", "invalid": "I"}


def cases():
    result = {}
    for split, name, n in [("train", "extra", 383), ("eval", "eval-extra", 93)]:
        extra = json.loads((ROOT / f"difficulty/{name}.json").read_text())
        qs = load(split)
        assert len(extra) == n and set(extra) <= {q["id"] for q in qs}
        for q in qs:
            key = q["id"]
            assert key not in result
            tests = q["tests"] + [[x, y] for _, x, y in extra.get(key, [])]
            assert len({tuple(x.split()) for x, _ in tests}) == len(tests) in (4, 8)
            result[key] = tests
    return result


def worklist(seed, arm):
    src = ROOT / str(seed) / arm
    dst = DEST / str(seed) / arm
    dst.mkdir(parents=True, exist_ok=True)
    for i in range(1, N_STEPS + 1):
        yield src / f"step-{i}.json", [
            src / f"paid-{i}-{r}.jsonl" for r in (0, 1)
        ], dst / f"audit-{i}.json", i
    for part, n in [("eval", 100), ("train", 400)]:
        for off in range(0, n // 2, 16):
            for rank in (0, 1):
                f = src / "evaluation" / f"{part}-{rank}-{off}.jsonl"
                yield f, [f], dst / f"{f.stem}.json", 0


def run():
    for line in (ROOT / "frozen.sha256").read_text().splitlines():
        h, p = line.split(maxsplit=1)
        assert sha(Path(p)) == h
    tests = cases()
    orders = {seed: schedule(seed) for seed in SEEDS}
    queues = {(s, a): list(worklist(s, a)) for s in SEEDS for a in ARMS}
    with tempfile.TemporaryDirectory() as tmp, ThreadPoolExecutor(32) as ex:
        check = private_runner(tmp)
        pending = {}
        last = time.monotonic()
        while queues or pending:
            for dst, (files, hashes, group) in list(pending.items()):
                if not all(task.done() for _, _, tasks in group for task in tasks):
                    continue
                res = [
                    [
                        key,
                        seed,
                        (
                            "".join(CODES[t.result()] for t in tasks)
                            if tasks
                            else "I" * len(tests[key])
                        ),
                    ]
                    for key, seed, tasks in group
                ]
                save(dst, dict(files=hashes, rows=res))
                del pending[dst]
                print("checked", dst.relative_to(DEST), len(res), flush=True)
                last = time.monotonic()
            for pair, todo in list(queues.items()):
                s, a = pair
                if len(pending) >= 12:
                    break
                if not todo:
                    del queues[pair]
                    continue
                flag, files, dst, step = todo[0]
                if not flag.is_file():
                    continue
                todo.pop(0)
                hashes = [sha(f) for f in files]
                if dst.exists():
                    assert json.loads(dst.read_text())["files"] == hashes
                    continue
                rows = [r for f in files for r in read(f)]
                if step:
                    assert len(rows) == BATCH * SAMPLES
                    for j, r in enumerate(rows):
                        q = orders[s][(step - 1) * BATCH + j // SAMPLES]
                        assert (r["id"], r["slot"], r["seed"]) == (
                            q["id"],
                            j % SAMPLES,
                            1000000 * s + 128 * step + j,
                        )
                group = []
                for r in rows:
                    code = extract(r)
                    tasks = (
                        [ex.submit(check, code, t) for t in tests[r["id"]]]
                        if code
                        else []
                    )
                    group.append((r["id"], r["seed"], tasks))
                pending[dst] = (files, hashes, group)
            if time.monotonic() - last > 3600:
                raise TimeoutError("No new audits in one hour")
            time.sleep(0.15 if pending else 0.5)
    save(
        DEST / "complete.json",
        dict(steps=N_STEPS, seeds=SEEDS, arms=ARMS, legend=CODES),
    )


if __name__ == "__main__":
    run()
