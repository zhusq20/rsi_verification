"""Keep the idle-card lock and conflict checks with a single running process group.

If the outer queue is interrupted, this wrapper still observes the current
worker. It never starts another job. A missing inventory or an unrelated
process on the assigned card ends only the wrapper's own session.
"""

import fcntl
import os
from pathlib import Path
import signal
import subprocess
import sys

from freeze import CACHE, HERE
from idle_run import devices, owned, vacant


def available_to_group(card, group, tag):
    return card is not None and all(owned(pid, group, tag) for pid in card[2])


def supervised(command, query, gpu, tag, controller):
    group = os.getpid()
    assert group == os.getpgrp() == os.getsid(0)
    child = None
    try:
        if not vacant(query()[gpu]):
            print("Card is no longer idle. Skipping worker.", flush=True)
            return 75
        child = subprocess.Popen(command, stdin=subprocess.DEVNULL, close_fds=True)
        # The queue already checks the full inventory. When it disappears we
        # take over the same check, in the worker group and with the same lock.
        while True:
            try:
                return child.wait(timeout=1.5)
            except subprocess.TimeoutExpired:
                if os.getppid() != controller and not available_to_group(
                    query().get(gpu), group, tag
                ):
                    print("Concurrent work detected. Releasing card", gpu, flush=True)
                    return 75
    finally:
        if child and child.poll() is None:
            os.killpg(group, signal.SIGKILL)


def main(fd, controller, command):
    gpu = int(os.environ["CUDA_VISIBLE_DEVICES"])
    tag = os.environ["REPLAY_GPU_RUN"]
    assert gpu in (6, 7) and len(tag) == 32
    lock = CACHE.parent / f"replay-gpu-{gpu}.lock"
    assert os.path.samefile(lock, f"/proc/self/fd/{fd}")
    fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    assert Path(command[2]).parent == HERE and command[1] == "-u"
    assert command[0] in (
        os.environ["SLIME_PY"],
        str(Path(os.environ["WORK"]) / "env/bin/python"),
    )
    return supervised(command, devices, gpu, tag, controller)


if __name__ == "__main__":
    sys.exit(main(int(sys.argv[1]), int(sys.argv[2]), sys.argv[3:]))
