"""CPU-only scoring service. Training loads only the eight paid tests."""

import json
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor

from batch_judge import private_runner
from paid_worker import extract
from decide import decide, permutations
from study import BATCH, DRAWS, file

STATUS = {"pass": "1", "wrong": "0", "runtime": "E", "timeout": "T"}


def grade(req, pool, check, executor):
    rows = req["rows"]
    assert len(rows) == BATCH * DRAWS
    assert len({r["id"] for r in rows}) == BATCH
    assert all(r["id"] == rows[i // 4 * 4]["id"] for i, r in enumerate(rows))
    codes = [extract(r) for r in rows]

    def run(i, j):
        return STATUS[check(codes[i], pool[rows[i]["id"]][j])] if codes[i] else "I"

    arm, seed, step = req["arm"], req["seed"], req["step"]
    order, tests, _ = permutations(seed, step)
    # Only parallelize the unconditional prefix. No speculative checks.
    width = {"confirm4": 3, "rotate": 4, "matched": 4, "sequential4": 0}[arm]
    jobs = {
        (4 * g + a, tests[g][0]): executor.submit(run, 4 * g + a, tests[g][0])
        for g in range(BATCH)
        for a in order[g][:width]
    }
    status = []

    def query(i, j):
        job = jobs.pop((i, j), None)
        result = job.result() if job is not None else run(i, j)
        status.append(result)
        return result == "1"

    result = decide(arm, seed, step, query, req["target"])
    assert not jobs and len(status) == result["calls"]
    result.update(valid=list(map(bool, codes)), status="".join(status))
    return result


def score_masks(rows, pool, check, executor):
    def mask(row):
        code = extract(row)
        tests = pool[row["id"]]
        if not code:
            return "I" * len(tests)
        return "".join(STATUS[check(code, t)] for t in tests)

    return list(executor.map(mask, rows))


def main(mode):
    n = {"paid": 8, "audit": 2, "dev": 10}[mode]
    pool = file(mode + ".json")
    assert all(len(t) == n for t in pool.values())
    with tempfile.TemporaryDirectory() as tmp, ThreadPoolExecutor(6) as ex:
        check = private_runner(tmp)
        print("READY", flush=True)
        for line in sys.stdin:
            req = json.loads(line)
            data = (
                grade(req, pool, check, ex)
                if mode == "paid"
                else score_masks(req, pool, check, ex)
            )
            print(json.dumps(data), flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
