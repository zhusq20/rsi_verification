"""Start detached post-update replay or held-out evaluation using the current run."""

import os
import subprocess
import sys
from pathlib import Path
from design import OUT

if __name__ == "__main__":
    for name in sys.argv[1:]:
        assert name in ("eval_rules", "replay")
        pid = OUT / f"{name}.pid"
        if pid.exists() and Path("/proc", pid.read_text().strip()).exists():
            raise RuntimeError("Already running: " + name)
        with (OUT / f"{name}.log").open("a") as log:
            p = subprocess.Popen(
                [sys.executable, str(Path(__file__).with_name(name + ".py"))],
                stdin=subprocess.DEVNULL,
                stdout=log,
                stderr=subprocess.STDOUT,
                start_new_session=True,
                env=dict(os.environ, CUDA_VISIBLE_DEVICES=""),
            )
        pid.write_text(str(p.pid))
        print(name, p.pid)
