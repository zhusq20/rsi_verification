"""Recover monitoring of our own marked subprocess if its queue host exited."""

import argparse
import fcntl
import os
from pathlib import Path
import signal
import time
from idle_run import devices, owned
from freeze import CACHE, HERE, OUT
from selection import read, save


def marker(pid, gpu):
    path = Path(f"/proc/{pid}")
    if not path.is_dir() or (path / "stat").read_text().split()[2] == "Z":
        return ""
    args = (path / "cmdline").read_bytes().split(b"\0")
    assert any(
        os.fsencode(HERE / name) in args
        for name in (
            "evaluate.py",
            "local_update.py",
            "resample.py",
            "train_replay.py",
            "score_replicate.py",
            "score_fork.py",
            "slot_step.py",
            "slot_draw.py",
            "stochastic.py",
            "availability_draws.py",
        )
    )
    env = (path / "environ").read_bytes().split(b"\0")
    assert f"CUDA_VISIBLE_DEVICES={gpu}".encode() in env
    tag = (
        next(v for v in env if v.startswith(b"REPLAY_GPU_RUN="))
        .split(b"=", 1)[1]
        .decode()
    )
    assert len(tag) == 32 and os.getpgid(pid) == pid
    return tag


def recover(phase):
    handle = (CACHE / f"runner-{phase}.lock").open("a")
    fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
    path = OUT / f"queue-{phase}.json"
    state = read(path)
    watching = {}

    def update():
        state["updated"] = time.strftime("%Y-%m-%d %H:%M:%S %Z")
        save(path, state)

    for name, row in list(state["active"].items()):
        g, pid = row["gpu"], row["pid"]
        assert g in (6, 7)
        tag = marker(pid, g)
        if not tag:
            state["active"].pop(name)
            continue
        lock = (CACHE.parent / f"replay-gpu-{g}.lock").open("a")
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            # New workers retain a copy of the lock while their queue is absent.
            args = (Path(f"/proc/{pid}") / "cmdline").read_bytes().split(b"\0")
            i = args.index(os.fsencode(HERE / "gpu_worker.py"))
            fd = int(args[i + 1])
            assert os.path.samefile(lock.name, f"/proc/{pid}/fd/{fd}")
        watching[name] = (g, pid, tag, lock)
        print("Observing existing worker", name, pid, g, flush=True)
    while watching:
        try:
            inventory = devices()
        except Exception:
            inventory = {}
        for name, (g, pid, tag, guard) in list(watching.items()):
            try:
                now = marker(pid, g)
            except FileNotFoundError:
                now = ""
            if now:
                assert now == tag
                if g not in inventory or any(
                    not owned(w, pid, tag) for w in inventory[g][2]
                ):
                    print("Yield", name, flush=True)
                    if marker(pid, g) == tag:
                        os.killpg(pid, signal.SIGKILL)
                continue
            state["active"].pop(name)
            watching.pop(name)
            print("Finished", name, flush=True)
            guard.close()
        update()
        if watching:
            time.sleep(2)
    update()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("phase")
    recover(p.parse_args().phase)
