"""Launch the five-arm experiment on four or eight local GPUs."""

import argparse
import os
from pathlib import Path
import socket
from subprocess import Popen, TimeoutExpired
import sys
import time

import httpx

from fixed_design import ARMS, SEEDS, design, prepare
from fixed_eurus import sha256

HERE = Path(__file__).resolve().parent
MODEL = Path("data/models/local_judge/Qwen3.6-35B-A3B-Q8_0.gguf")


def placement(devices):
    if len(devices) not in (4, 8) or len(set(devices)) != len(devices):
        raise ValueError("Select four or eight distinct GPUs")
    return devices[:5] if len(devices) == 8 else [*devices, devices[-1]]


def run(args):
    out = args.root.resolve()
    devices = os.getenv("CUDA_VISIBLE_DEVICES", ",".join(map(str, range(8)))).split(",")
    allocation = out.parent / "math500-4096" / "inline.json"
    if allocation.is_file():
        import json

        allowed = json.loads(allocation.read_text())["devices"]
        if devices != list(map(str, allowed)):
            raise ValueError(f"This study is assigned to GPUs {allowed}")
    solvers = placement(devices)
    endpoints = len(devices)
    if not os.getenv("SLIME_N_ROOT"):
        raise ValueError("Source experiments/tango/env.sh first")
    if out.exists() and not args.resume:
        raise FileExistsError("Select a fresh directory for this run")
    if not args.gguf.is_file():
        raise FileNotFoundError(args.gguf)
    for n in range(endpoints):
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", args.port + n))
    if not args.resume:
        out.mkdir(parents=True)
        prepare(out, args.seed, args.pilot)
    cfg = design(out)
    if args.resume:
        from fixed_check import check_inputs

        check_inputs(out)
    print("Run", out, "seed", cfg["seed"], "steps", cfg["steps"], flush=True)
    print("Judge GPUs", devices, "solver GPUs", solvers, flush=True)
    if sha256(args.gguf) != cfg["judge"]["sha256"]:
        raise ValueError("Unexpected judge weights")
    jobs = {}
    logs = out / "logs"
    logs.mkdir(exist_ok=args.resume)

    def start(name, argv, **env):
        with (logs / (name + ".log")).open("a") as log:
            jobs[name] = Popen(
                argv, stdout=log, stderr=log, env=dict(os.environ, **env)
            )

    def check():
        for name, job in jobs.items():
            status = job.poll()
            if status is not None and (status or name.startswith("server")):
                raise RuntimeError(f"{name} exited {status}, see {logs}")

    def python(name, script, *argv, **env):
        start(name, [sys.executable, "-u", HERE / script, out, *argv], **env)

    try:
        for i, device in enumerate(devices):
            start(
                f"server{i}",
                [
                    "bash",
                    HERE / "serve_local_judge.sh",
                    args.gguf,
                    str(args.port + i),
                    "35b",
                ],
                CUDA_VISIBLE_DEVICES=device,
                JUDGE_CONTEXT=str(cfg["judge_context"]),
                JUDGE_SLOTS=str(cfg["judge_slots"] * (8 // endpoints)),
                LLAMA_SERVER=os.getenv(
                    "LLAMA_SERVER",
                    str(Path("runs/local_judge/llama-bin/llama-server").resolve()),
                ),
            )
        deadline = time.monotonic() + 600
        with httpx.Client(trust_env=False, timeout=3) as c:
            for i in range(endpoints):
                while True:
                    check()
                    if time.monotonic() > deadline:
                        raise TimeoutError("Local judge startup")
                    try:
                        if c.get(f"http://127.0.0.1:{args.port + i}/health").is_success:
                            break
                    except httpx.HTTPError:
                        pass
                    time.sleep(1)
        python(
            "judging", "fixed_judge.py", str(args.port), FIXED_ENDPOINTS=str(endpoints)
        )
        ready_logs = {}
        for i, arm in enumerate(ARMS):
            device = solvers[i]
            if device in ready_logs:
                # Avoid overlapping vLLM memory profiling on the shared GPU.
                logfile, offset = ready_logs[device]
                deadline = time.monotonic() + 600
                while True:
                    check()
                    with logfile.open("rb") as stream:
                        stream.seek(offset)
                        if b"READY " in stream.read():
                            break
                    if time.monotonic() > deadline:
                        raise TimeoutError("Solver startup on shared GPU")
                    time.sleep(1)
            path = logs / f"{arm}.log"
            ready_logs[device] = (path, path.stat().st_size if path.exists() else 0)
            python(
                arm,
                "fixed_solver.py",
                arm,
                CUDA_VISIBLE_DEVICES=device,
                SOLVER_GPU_FRACTION="0.16" if solvers.count(device) > 1 else "0.26",
                VLLM_USE_V1="0",
                VLLM_NO_USAGE_STATS="1",
                VLLM_DISABLE_COMPILE_CACHE="1",
                PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True",
                VLLM_PORT=str(19600 + 100 * i),
                MASTER_PORT=str(27610 + i),
            )
        while True:
            check()
            if all(jobs[a].poll() == 0 for a in [*ARMS, "judging"]):
                break
            time.sleep(2)
    finally:
        for job in jobs.values():
            if job.poll() is None:
                job.terminate()
        for job in jobs.values():
            try:
                job.wait(timeout=20)
            except TimeoutExpired:
                job.kill()
                job.wait()
    print("Finished", out)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path, help="Fresh run directory")
    p.add_argument("--gguf", type=Path, default=MODEL)
    p.add_argument("--port", type=int, default=18840)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument(
        "--resume",
        action="store_true",
        help="Verify inputs and continue an interrupted run",
    )
    mode.add_argument(
        "--pilot", action="store_true", help="Repeat the legacy 8-step MATH pilot"
    )
    mode.add_argument("--seed", type=int, choices=SEEDS, default=SEEDS[0])
    run(p.parse_args())
