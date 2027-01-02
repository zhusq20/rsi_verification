"""Wait for each frozen set of candidates, then run one distributed intervention."""

import os
import sys
import time
import subprocess
import fcntl
from pathlib import Path
from data import OUT, save

here = Path(__file__).resolve().parent


def run():
    with (OUT / "measure.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        for m in ["hidden0", "visible200", "public200", "hidden200"]:
            d = OUT / m
            if (d / "measured.json").exists():
                continue
            print("waiting", m, time.ctime(), flush=True)
            for wait in range(1800):
                if all((d / f"graded-{i}.json").exists() for i in range(8)):
                    break
                time.sleep(2)
            else:
                raise TimeoutError(m)
            print("starting", m, time.ctime(), flush=True)
            subprocess.run([sys.executable, str(here / "samples.py"), m], check=True)
            with (d / "measure.log").open("a") as f:
                subprocess.run(
                    [
                        sys.executable,
                        "-m",
                        "torch.distributed.run",
                        "--standalone",
                        "--nproc-per-node=8",
                        str(here / "measure.py"),
                        m,
                    ],
                    stdout=f,
                    stderr=subprocess.STDOUT,
                    env=dict(os.environ, CUDA_VISIBLE_DEVICES="0,1,2,3,4,5,6,7"),
                    check=True,
                )
            save(d / "measured.json", dict(mode=m, finished=time.time()))
            print("finished", m, time.ctime(), flush=True)
            if (here / "summary.py").exists():
                subprocess.run([sys.executable, str(here / "summary.py")], check=False)
        save(OUT / "measured.json", dict(finished=time.time()))


if __name__ == "__main__":
    if "run" in sys.argv:
        run()
    else:
        with (OUT / "queue.log").open("a") as f:
            p = subprocess.Popen(
                [sys.executable, __file__, "run"],
                stdin=subprocess.DEVNULL,
                stdout=f,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
            (OUT / "queue.pid").write_text(str(p.pid))
            print("queue", p.pid)
