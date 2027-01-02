"""Launch each arm as a separate torchrun group in a new session."""

import os
import subprocess
import sys
from pathlib import Path
from design import ARMS, OUT, SEED

here = Path(__file__).resolve().parent
if __name__ == "__main__":
    jobs = sys.argv[1:] or ARMS
    assert len(set(jobs)) == len(jobs) and set(jobs) <= set(ARMS)
    for arm in jobs:
        path = OUT / arm
        state = Path(os.environ["WORK"]) / f"{OUT.name}-{arm}-{SEED}.pt"
        pidfile = OUT / f"{arm}.pid"
        if pidfile.exists() and Path("/proc", pidfile.read_text().strip()).exists():
            raise RuntimeError("Existing launcher: " + arm)
        if (path / "complete.json").exists():
            raise RuntimeError("Already finished: " + arm)
        if os.getenv("RESUME") == "1":
            assert state.exists()
        else:
            assert not path.exists() and not state.exists()
    subprocess.run([sys.executable, str(here / "check.py")], check=True)
    for arm in jobs:
        with (OUT / f"{arm}.log").open("a") as log:
            proc = subprocess.Popen(
                ["bash", str(here / "launch.sh"), arm],
                start_new_session=True,
                stdin=subprocess.DEVNULL,
                stdout=log,
                stderr=subprocess.STDOUT,
            )
        (OUT / f"{arm}.pid").write_text(str(proc.pid))
        print(arm, proc.pid)
