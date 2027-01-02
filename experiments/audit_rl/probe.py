"""Isolated worker. No access to evaluation scores is needed in the training loop."""

import json
import os
import sys
import subprocess
import tempfile
from concurrent.futures import ThreadPoolExecutor
from game import requests, load
from samples import extract


def start_worker(arm):
    proc = subprocess.Popen(
        ["/opt/conda/bin/python", os.path.abspath(__file__), arm],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        text=True,
        env={**os.environ, "CUDA_VISIBLE_DEVICES": ""},
    )
    assert proc.stdout.readline().strip() == "READY"
    return proc


def grade(proc, rows, decision):
    print(
        json.dumps(
            [decision, [{k: r[k] for k in ("id", "stopped", "response")} for r in rows]]
        ),
        file=proc.stdin,
        flush=True,
    )
    for r, s in zip(rows, json.loads(proc.stdout.readline()), strict=True):
        r["scores"] = s


def serve(arm):
    from batch_judge import private_runner

    cases = {q["id"]: q["tests"] for q in load("train")}
    assert all(len(t) == 4 for t in cases.values())
    with tempfile.TemporaryDirectory() as folder, ThreadPoolExecutor(8) as pool:
        check = private_runner(folder)
        print("READY", flush=True)
        for line in sys.stdin:
            decision, rows = json.loads(line)
            codes = [extract(r) for r in rows]

            def one(job):
                i, t = job
                return (
                    check(codes[i], cases[rows[i]["id"]][t])[0].upper()
                    if codes[i]
                    else "I"
                )

            print(
                json.dumps(
                    requests(arm, *decision, lambda jobs: list(pool.map(one, jobs)))
                ),
                flush=True,
            )


if __name__ == "__main__":
    serve(sys.argv[1])
