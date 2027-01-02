"""Start local observers in independent sessions, with logs below OUT."""

import os
import subprocess
import sys
from pathlib import Path

from hidden_data import OUT

for name in sys.argv[1:]:
    assert name in (
        "heldout",
        "audit_single",
        "audit_eight",
        "audit_eval",
        "monitor",
        "follow",
    )
    path = OUT / (name + ".pid")
    if path.exists() and Path("/proc", path.read_text().strip()).exists():
        raise RuntimeError(name)
    script, args = (
        ("audit", [name.split("_")[1]]) if name.startswith("audit_") else (name, [])
    )
    with (OUT / (name + ".log")).open("a") as f:
        p = subprocess.Popen(
            [sys.executable, str(Path(__file__).with_name(script + ".py")), *args],
            env=dict(
                os.environ,
                CUDA_VISIBLE_DEVICES="" if name != "heldout" else "0,1,2,3,4,5,6,7",
            ),
            start_new_session=True,
            stdin=subprocess.DEVNULL,
            stdout=f,
            stderr=subprocess.STDOUT,
        )
    path.write_text(str(p.pid))
    print(name, p.pid)
