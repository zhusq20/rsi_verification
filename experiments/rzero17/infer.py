"""Run only local inference. Every GPU handles a separate shard."""

import json
import os
from pathlib import Path
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor

NEW = Path(os.environ["NEW"])
LOG = Path(os.environ["ARCHIVE"]) / "logs"
FAST = Path(os.environ["STORAGE_PATH"])
name, kind, model = sys.argv[1:4]
devices = sys.argv[4:] or list(range(8))
expected = 8


def run(gpu, shard):
    root = FAST / "generated_question"
    if kind == "candidate":
        if (root / f"{name}_{shard}.json").exists():
            if len(json.loads((root / f"{name}_{shard}.json").read_text())) == 1000:
                return
            raise ValueError("Partial candidate shard")
        args = [
            "question_generate/question_generate.py",
            "--model",
            model,
            "--num_samples",
            "1000",
            "--suffix",
            str(shard),
            "--save_name",
            name,
        ]
    elif kind == "vote":
        path = root / f"{name}_{shard}_results.json"
        if path.exists() and len(json.loads(path.read_text())) > 0:
            return
        args = [
            "question_evaluate/evaluate.py",
            "--model",
            model,
            "--num_samples",
            "10",
            "--suffix",
            str(shard),
            "--save_name",
            name,
        ]
    elif kind == "eval":
        folder = FAST / "evaluation" / name
        if all(
            (folder / f"{mode}-{shard}.jsonl").exists()
            for mode in ("greedy", "sample32")
        ):
            return
        args = [str(NEW / "eval_generate.py"), model, name, str(shard)]
    else:
        raise ValueError(kind)
    print("Start", kind, name, shard, gpu, flush=True)
    # Concurrent vLLM initializations can select the same ephemeral TCPStore port.
    with (LOG / f"{name}.{kind}.{shard}.log").open("ab+") as out:
        for attempt in range(3):
            start = out.tell()
            try:
                subprocess.run(
                    [sys.executable, *args],
                    env=dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu)),
                    check=True,
                    stdout=out,
                    stderr=subprocess.STDOUT,
                )
                break
            except subprocess.CalledProcessError:
                out.seek(start)
                if b"EADDRINUSE" not in out.read() or attempt == 2:
                    raise
                time.sleep(2 + shard)
    print("Complete", kind, name, shard, gpu, flush=True)


def gpu_worker(i):
    for j in range(i, expected, len(devices)):
        run(devices[i], j)


if __name__ == "__main__":
    with ThreadPoolExecutor(len(devices)) as pool:
        list(pool.map(gpu_worker, range(len(devices))))
