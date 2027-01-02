import sys
import os
import subprocess
from data import OUT
from pathlib import Path

for rank in range(8):
    name = sys.argv[1]
    pid = OUT / f"{name}-{rank}.pid"
    if pid.exists() and Path("/proc", pid.read_text().strip()).exists():
        raise RuntimeError("Already running")
    with (OUT / f"{name}-{rank}.log").open("a") as f:
        p = subprocess.Popen(
            [sys.executable, str(Path(__file__).with_name(name + ".py")), str(rank)],
            start_new_session=True,
            stdin=subprocess.DEVNULL,
            stdout=f,
            stderr=subprocess.STDOUT,
            env=dict(os.environ, CUDA_VISIBLE_DEVICES=str(rank)),
        )
    pid.write_text(str(p.pid))
    print(name, rank, p.pid)
