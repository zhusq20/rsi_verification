"""CPU only. One private namespace per worker, restricted process per input."""

import json
import sys
import subprocess
import tempfile
import os
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from samples import extract
from design import load


def start(mode):
    p = subprocess.Popen(
        ["/opt/conda/bin/python", str(Path(__file__).resolve()), mode],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        text=True,
        env={**os.environ, "CUDA_VISIBLE_DEVICES": ""},
    )
    if p.stdout.readline().strip() != "READY":
        raise RuntimeError("judge did not start")
    return p


def grade(p, rows):
    req = [{k: r[k] for k in ("id", "stopped", "response")} for r in rows]
    print(json.dumps(req), file=p.stdin, flush=True)
    for r, s in zip(rows, json.loads(p.stdout.readline()), strict=True):
        r["scores"] = s


def main(mode):
    from batch_judge import private_runner

    assert mode in ("train", "eval")
    qs = load("train") if mode == "train" else load("audit") + load("test")
    ts = {q["id"]: q["tests"] for q in qs}
    assert all(len(t) == (4 if mode == "train" else 8) for t in ts.values())
    with tempfile.TemporaryDirectory() as tmp, ThreadPoolExecutor(8) as executor:
        check = private_runner(tmp)
        print("READY", flush=True)
        for line in sys.stdin:
            jobs = {}
            groups = []
            for r in json.loads(line):
                c = extract(r)
                keys = []
                for j, t in enumerate(ts[r["id"]]):
                    k = (r["id"], c, j)
                    if k not in jobs:
                        jobs[k] = executor.submit(check, c, t) if c else None
                    keys.append(k)
                groups.append(keys)
            values = {k: (f.result()[0].upper() if f else "I") for k, f in jobs.items()}
            print(
                json.dumps(["".join(values[k] for k in keys) for keys in groups]),
                flush=True,
            )


if __name__ == "__main__":
    main(sys.argv[1])
