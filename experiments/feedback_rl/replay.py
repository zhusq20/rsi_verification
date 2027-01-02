"""Read-only replay of fresh samples, in a separate CPU process and network namespace."""

import json
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor

from batch_judge import private_runner
from paid_worker import cases, extract


def replay(check, pool, row):
    code = extract(row)
    if not code:
        return "I" * 10
    # Run each test independently, including H when S fails and vice versa.
    names = {"pass": "1", "wrong": "0", "runtime": "E", "timeout": "T"}
    mask = "".join(names[check(code, t)] for t in pool[row["id"]]["tests"])
    assert len(mask) == 10
    return mask


if __name__ == "__main__":
    pool = {**cases("train"), **cases("eval")}
    assert len(pool) == 605
    with tempfile.TemporaryDirectory() as tmp, ThreadPoolExecutor(12) as ex:
        check = private_runner(tmp)
        print("READY", flush=True)
        for line in sys.stdin:
            rows = json.loads(line)
            print(
                json.dumps(list(ex.map(lambda r: replay(check, pool, r), rows))),
                flush=True,
            )
