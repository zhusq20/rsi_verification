"""Launch on one eight-GPU node. Invoke after sourcing slime_env.sh."""

import argparse
import json
import os
import shutil
import subprocess
from pathlib import Path

from hidden_data import ARMS, OUT, SEED, STEPS, order, sha


def launch():
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["benchmark", "resume", "fresh"])
    parser.add_argument(
        "--layout",
        choices=["both", *ARMS],
        default="both",
        help="both runs two independent 4-GPU replicas. One arm uses 8 GPUs.",
    )
    parser.add_argument(
        "--out", type=Path, help="New directory for benchmark or fresh training"
    )
    parser.add_argument("--steps", type=int, default=10, help="Benchmark only")
    args = parser.parse_args()
    order()
    meta = json.loads((OUT / "settings.json").read_text())
    for name, digest in meta["hashes"].items():
        assert sha(OUT / name) == digest
    for name, digest in meta["weights"].items():
        assert sha(Path(os.environ["MODEL"]) / name) == digest
    bench = args.mode == "benchmark"
    resume = args.mode == "resume"
    if resume:
        if args.out:
            parser.error("Resume uses OUT from the environment")
        dest = OUT
    else:
        if not args.out or not 1 <= args.steps < STEPS:
            parser.error("Provide a new --out and a valid step count")
        dest = args.out.resolve()
        dest.mkdir(parents=True, exist_ok=False)
        for name in [*meta["hashes"], "settings.json"]:
            shutil.copyfile(OUT / name, dest / name)
    arms = ARMS if args.layout == "both" else (args.layout,)
    dp = 8 // len(arms)
    restored = []
    for arm in arms:
        pidfile = dest / f"{arm}.pid"
        if pidfile.exists():
            pid = pidfile.read_text().strip()
            if Path("/proc", pid).exists():
                raise RuntimeError(f"{arm} already running at PID {pid}")
        folder = dest / arm
        state = Path(os.environ["WORK"]) / f"{dest.name}-{arm}-{SEED}.pt"
        if resume:
            import torch

            saved = torch.load(state, weights_only=True, mmap=True, map_location="cpu")
            progress = json.loads((folder / "progress.json").read_text())
            step = saved["step"]
            assert (
                step == progress["step"] < STEPS
                and not (folder / "complete.json").exists()
            )
            assert saved["plan"]["arm"] == arm and saved["plan"][
                "settings_sha256"
            ] == sha(dest / "settings.json")
            assert saved["opt"]["state"] and not list(folder.glob(f"paid-{step + 1}-*"))
            restored.append(step)
        elif state.exists() or folder.exists():
            raise RuntimeError("Output or local checkpoint already exists")
    assert len(set(restored)) <= 1
    for i, arm in enumerate(arms):
        cards = ",".join(str(j) for j in range(i * dp, (i + 1) * dp))
        env = dict(
            os.environ,
            OUT=str(dest),
            RESUME=str(int(resume)),
            BENCH_STEPS=str(args.steps if bench else 0),
            CUDA_VISIBLE_DEVICES=cards,
        )
        cmd = [
            env["SLIME_PY"],
            "-m",
            "torch.distributed.run",
            "--master_addr=127.0.0.1",
            f"--master_port={29857 + i}",
            f"--nproc_per_node={dp}",
            str(Path(__file__).with_name("train_hidden.py")),
            arm,
            "--slime",
        ]
        with (dest / f"{arm}.log").open("a") as log:
            p = subprocess.Popen(
                cmd,
                env=env,
                start_new_session=True,
                stdin=subprocess.DEVNULL,
                stdout=log,
                stderr=subprocess.STDOUT,
            )
        (dest / f"{arm}.pid").write_text(str(p.pid))
        print(arm, cards, p.pid, dest)


if __name__ == "__main__":
    launch()
