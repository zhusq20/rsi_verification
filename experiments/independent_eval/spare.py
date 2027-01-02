"""One optional accelerator, strictly behind all online jobs and all existing users."""

import fcntl
import os
from pathlib import Path
import subprocess
import sys
import time
import uuid
from idle_run import devices, vacant
from gpu_worker import supervised
from panel import ARMS, DEST, read
from primary import DEST as MAIN
from generate42 import BLOCK

# Never queue on the four cards currently serving online RL, even between jobs.
CANDIDATES = {1, 2, 6, 7}
LOCKS = Path("/dev/shm/rsi_partial")


def guard(fd):
    gpu = int(os.environ["CUDA_VISIBLE_DEVICES"])
    assert gpu in CANDIDATES
    assert os.path.samefile(LOCKS / f"replay-gpu-{gpu}.lock", f"/proc/self/fd/{fd}")
    fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    return supervised(
        [os.environ["SLIME_PY"], "-u", "-B", "-m", "generate42", "gpu"],
        devices,
        gpu,
        os.environ["REPLAY_GPU_RUN"],
        -1,
    )


def pending(root):
    files = {p.name for p in root.glob("[0-9]*-*.json")}
    return any(
        f"{i:04d}-{a}.json" not in files
        for i in range(0, read(root / "plan.json")["n"], BLOCK)
        for a in ARMS
    )


def queue():
    idle = {}
    failures = 0
    print(
        time.ctime(), "waiting for an unused device on", sorted(CANDIDATES), flush=True
    )
    while True:
        todo = [
            (k, r) for k, r in [("primary", MAIN), ("extension", DEST)] if pending(r)
        ]
        if not todo:
            return
        try:
            cards = devices()
        except (OSError, subprocess.SubprocessError):
            cards = {}
        now = time.monotonic()
        idle = {
            g: idle.get(g, now) for g in CANDIDATES if g in cards and vacant(cards[g])
        }
        for g, start in idle.items():
            if now - start < 90:
                continue
            with (LOCKS / f"replay-gpu-{g}.lock").open("a") as lock:
                try:
                    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    continue
                if not vacant(devices()[g]):
                    continue
                for k, root in todo:
                    if not vacant(devices()[g]):
                        break
                    tag = uuid.uuid4().hex
                    with (root / "gpu.log").open("a") as log:
                        proc = subprocess.Popen(
                            [
                                sys.executable,
                                "-B",
                                "-u",
                                "-m",
                                "spare",
                                str(lock.fileno()),
                            ],
                            pass_fds=(lock.fileno(),),
                            env=dict(
                                os.environ,
                                INDEPENDENT_PANEL=k,
                                CUDA_VISIBLE_DEVICES=str(g),
                                REPLAY_GPU_RUN=tag,
                            ),
                            stdin=subprocess.DEVNULL,
                            stdout=log,
                            stderr=subprocess.STDOUT,
                            start_new_session=True,
                        )
                        print(time.ctime(), "start", k, g, proc.pid, flush=True)
                        rc = proc.wait()
                        print(time.ctime(), "end", k, g, rc, flush=True)
                        if rc:
                            if rc not in (75, -9):
                                failures += 1
                            if failures >= 3:
                                raise RuntimeError(
                                    "GPU helper failed; CPU work remains independent"
                                )
                            break
            idle = {}
            break
        time.sleep(18)


if __name__ == "__main__":
    if len(sys.argv) > 1:
        sys.exit(guard(int(sys.argv[1])))
    queue()
