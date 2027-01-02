"""Start the frozen evaluation queue once this card's trainer has exited."""

import os
import sys
import time
from pathlib import Path

from design import ROOT


def running(pid):
    path = Path(f"/proc/{pid}/stat")
    try:
        return path.read_text().split(") ")[1].split()[0] not in ("Z", "X")
    except FileNotFoundError:
        return False


if __name__ == "__main__":
    gpu = int(sys.argv[1])
    label = f"p1-{gpu}" if gpu < 4 else "p2-42" if gpu < 6 else "p2-137"
    pid = int((ROOT / f"{label}.pid").read_text())
    print("Waiting for", label, pid)
    while running(pid):
        time.sleep(20)
    if gpu < 4:
        assert "TRAINING QUEUE DRAINED" in (ROOT / f"{label}.log").read_text()
    else:
        assert (ROOT / label[3:] / "p2" / "switch" / "complete.json").exists()
    python = os.environ["SLIME_PY"]
    os.execv(python, [python, str(Path(__file__).with_name("evaluate.py")), str(gpu)])
