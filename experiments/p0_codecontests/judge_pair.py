"""Each valid program runs in a fresh restricted child per test."""

import json
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from batch_judge import private_runner
from paid_worker import extract
from protocol import training


def run():
    pool, _ = training()
    with tempfile.TemporaryDirectory() as tmp, ThreadPoolExecutor(10) as ex:
        check = private_runner(tmp)
        print("READY", flush=True)
        for line in sys.stdin:
            jobs = []
            for r in json.loads(line):
                code = extract(r)
                ts = pool[r["id"]]["pair"]
                jobs.append(
                    [
                        ex.submit(check, code, ts[j]) if code else None
                        for j in [r["show"], 1 - r["show"]]
                    ]
                )
            print(
                json.dumps([[f.result() if f else "invalid" for f in g] for g in jobs]),
                flush=True,
            )


if __name__ == "__main__":
    run()
