"""Finite queue for this experiment only. Never allocate on top of a compute process."""

from __future__ import annotations

import argparse
import fcntl
import os
import shutil
import signal
import subprocess
import time
import uuid
from pathlib import Path

from freeze import OUT, CACHE, HERE, PLAN
from selection import ARMS, FIRST, LAST, save, sha


def query(kind, fields):
    raw = subprocess.check_output(
        ["nvidia-smi", f"--query-{kind}={fields}", "--format=csv,noheader,nounits"],
        text=True,
        timeout=8,
    )
    return [
        [s.strip() for s in line.split(",")]
        for line in raw.splitlines()
        if line.strip()
    ]


def devices():
    cards = query("gpu", "index,uuid,memory.used,utilization.gpu")
    active = query("compute-apps", "gpu_uuid,pid")
    return {
        int(i): (int(mem), int(util), {int(p) for u, p in active if u == gpu})
        for i, gpu, mem, util in cards
    }


def vacant(card):
    mem, util, pids = card
    return not pids and mem <= 128 and util == 0


def owned(pid, group, tag):
    """Access only the run marker or process-group ID of a process on our card."""
    try:
        if os.getpgid(pid) == group:
            return True
        return f"REPLAY_GPU_RUN={tag}".encode() in Path(
            f"/proc/{pid}/environ"
        ).read_bytes().split(b"\0")
    except FileNotFoundError:
        return True
    except (PermissionError, OSError):
        return False


def stop(process):
    # Each job was launched in its own new session. Never signal another user's worker.
    if process.poll() is None:
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        process.wait(timeout=15)


def terminate_queue(signum, _frame):
    """Exit via the run-loop cleanup if the calling shell goes away."""
    raise SystemExit(128 + signum)


def jobs(phase, arms):
    if phase == "score":
        from score_replicate import ARMS as REPLICAS

        assert set(arms) <= set(REPLICAS)
        training = {
            f"train-{a}": (
                a,
                "score_replicate.py",
                ["train", a],
                OUT / a / "complete.json",
            )
            for a in arms
        }
        return {
            **training,
            **jobs("eval", arms),
            **jobs("supplement", arms),
            **jobs("probe", arms),
        }
    if phase in ("controls", "control_probes"):
        from factorial import NEW

        assert set(arms) <= set(NEW)
        if phase == "control_probes":
            return jobs("probe", arms)
        return {**jobs("train", arms), **jobs("eval", arms), **jobs("supplement", arms)}
    if phase in ("fresh", "second"):
        assert arms == "S"
        return {
            phase + "-S": (
                "S",
                "resample.py",
                ["--" + phase],
                OUT / "resample" / phase / "summary.json",
            )
        }
    if phase == "resample":
        assert arms == "S"
        return {"resample-S": ("S", "resample.py", [], OUT / "resample/S/summary.json")}
    if phase == "stochastic":
        assert arms == "S"
        return {
            "stochastic-S": (
                "S",
                "stochastic.py",
                ["run"],
                OUT / "stochastic/summary.json",
            )
        }
    if phase == "availability":
        assert arms == "S"
        return {
            "availability-S": (
                "S",
                "availability_draws.py",
                ["run"],
                OUT / "availability/summary.json",
            )
        }
    if phase == "slot_draw":
        assert arms == "S"
        return {
            "slot-draw-S": (
                "S",
                "slot_draw.py",
                ["run"],
                OUT / "resample/slots/summary.json",
            )
        }
    if phase == "slot_steps":
        assert set(arms) <= {"R", "T"}
        return {
            "slot-step-" + m: (
                m,
                "slot_step.py",
                [m],
                OUT / f"fork/slot/{m}/summary.json",
            )
            for m in arms
        }
    if phase == "score_fork":
        assert arms == "S"
        return {
            "score-fork-S": (
                "S",
                "score_fork.py",
                ["run"],
                OUT / "fork/score/summary.json",
            )
        }
    if phase == "fork":
        assert arms == "S"
        return {"fork-S": ("S", "local_update.py", [], OUT / "fork/S/summary.json")}
    queue = {}
    for arm in arms:
        if phase in ("train", "pilot"):
            queue["train-" + arm] = (
                arm,
                "train_replay.py",
                [arm],
                OUT / arm / "complete.json",
            )
    if phase in ("eval", "pilot", "supplement", "probe"):
        panel = "original" if phase in ("eval", "pilot") else phase
        for arm in arms:
            queue[panel + "-" + arm] = (
                arm,
                "evaluate.py",
                [arm, panel],
                OUT / panel / arm / "summary.json",
            )
    return queue


def run(phase, arms, limit, gpus, idle_seconds, hours):
    assert not os.environ["CUDA_VISIBLE_DEVICES"] and sha(PLAN) == sha(
        OUT / "plan.json"
    )
    if phase in ("controls", "control_probes"):
        from factorial import verify

        verify()
    if phase == "score":
        from score_replicate import verify

        verify()
    assert gpus and set(gpus) <= {6, 7}
    queue = jobs(phase, arms)
    assert queue and 1 <= limit <= 2 and idle_seconds >= 30
    lock = (CACHE / f"runner-{phase}.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    ready_since, running, failed = {}, {}, []
    status = OUT / f"queue-{phase}.json"
    deadline = time.monotonic() + hours * 3600

    def write():
        state = {
            name: {"gpu": g, "pid": proc.pid} for name, (g, proc, *_) in running.items()
        }
        save(
            status,
            dict(
                updated=time.strftime("%Y-%m-%d %H:%M:%S %Z"),
                active=state,
                done=[n for n, (*_, dest) in queue.items() if dest.is_file()],
                failed=failed,
                allowed=sorted(gpus),
                phase=phase,
            ),
        )

    def event(*args):
        print(time.strftime("%Y-%m-%d %H:%M:%S %Z"), *args, flush=True)

    event(
        "Waiting for unoccupied GPUs",
        sorted(gpus),
        "concurrency",
        limit,
        "jobs",
        list(queue),
    )
    try:
        while time.monotonic() < deadline:
            now = time.monotonic()
            try:
                cards = devices()
            except (subprocess.SubprocessError, OSError, ValueError) as e:
                event("GPU inventory unavailable", str(e))
                cards = {}
            ready_since = {
                g: ready_since.get(g, now)
                for g, card in cards.items()
                if g in gpus and vacant(card)
            }
            for name, (g, proc, flag, guard) in list(running.items()):
                code = proc.poll()
                if code is not None:
                    event(name, "exited", code)
                    if code == 75:
                        event("Rechecking availability", g, name)
                    elif code or not queue[name][-1].is_file():
                        failed.append(name)
                elif g not in cards or any(
                    not owned(pid, proc.pid, flag) for pid in cards[g][2]
                ):
                    event("Yielding", g, "stopping only our own group", proc.pid, name)
                    stop(proc)
                else:
                    continue
                ready_since.pop(g, None)
                guard.close()
                del running[name]
            if not running and (
                failed or all(dest.exists() for *_, dest in queue.values())
            ):
                write()
                if failed:
                    raise RuntimeError(f"inspect failed jobs {failed}")
                return
            for name, (arm, worker, args, dest) in queue.items():
                if len(running) >= limit or failed:
                    break
                if name in running or dest.exists():
                    continue
                training = worker in ("train_replay.py", "score_replicate.py")
                if (
                    phase
                    in (
                        "fork",
                        "resample",
                        "fresh",
                        "second",
                        "score_fork",
                        "slot_steps",
                        "slot_draw",
                        "stochastic",
                        "availability",
                    )
                    and not (OUT / "S/complete.json").is_file()
                ):
                    continue
                if training:
                    if arm != "S" and not (OUT / f"shared-{FIRST}.jsonl").exists():
                        continue
                    if shutil.disk_usage(CACHE).free < 55 * 2**30:
                        continue
                elif arm != "A" and not (OUT / arm / f"verified-{LAST}.json").exists():
                    continue
                if not (HERE / worker).is_file():
                    continue
                for g in sorted(ready_since, reverse=True):
                    if now - ready_since[g] < idle_seconds or any(
                        x[0] == g for x in running.values()
                    ):
                        continue
                    guard = (CACHE.parent / f"replay-gpu-{g}.lock").open("a")
                    try:
                        fcntl.flock(guard, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    except BlockingIOError:
                        guard.close()
                        continue
                    if not vacant(devices()[g]):
                        ready_since.pop(g)
                        guard.close()
                        continue
                    flag = uuid.uuid4().hex
                    env = dict(
                        os.environ, CUDA_VISIBLE_DEVICES=str(g), REPLAY_GPU_RUN=flag
                    )
                    exe = (
                        env["SLIME_PY"]
                        if training
                        or phase
                        in (
                            "fork",
                            "resample",
                            "fresh",
                            "second",
                            "score_fork",
                            "slot_steps",
                            "slot_draw",
                            "stochastic",
                            "availability",
                        )
                        else str(Path(env["WORK"]) / "env/bin/python")
                    )
                    with (OUT / (name + ".log")).open("a") as log:
                        proc = subprocess.Popen(
                            [
                                "/opt/conda/bin/python",
                                "-u",
                                str(HERE / "gpu_worker.py"),
                                str(guard.fileno()),
                                str(os.getpid()),
                                exe,
                                "-u",
                                str(HERE / worker),
                                *args,
                            ],
                            pass_fds=(guard.fileno(),),
                            stdout=log,
                            stderr=subprocess.STDOUT,
                            env=env,
                            start_new_session=True,
                            stdin=subprocess.DEVNULL,
                        )
                    running[name] = (g, proc, flag, guard)
                    event("started", name, "gpu", g, "pid", proc.pid)
                    ready_since.pop(g)
                    break
            write()
            time.sleep(3 if running else 6)
        raise TimeoutError(f"{phase} exceeded {hours} hours")
    finally:
        for _, p, _, guard in running.values():
            stop(p)
            guard.close()
        running.clear()
        write()


if __name__ == "__main__":
    for sig in (signal.SIGTERM, signal.SIGHUP):
        signal.signal(sig, terminate_queue)
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "phase",
        choices=[
            "train",
            "eval",
            "pilot",
            "supplement",
            "fork",
            "score_fork",
            "slot_steps",
            "slot_draw",
            "stochastic",
            "availability",
            "probe",
            "resample",
            "controls",
            "control_probes",
            "score",
            "fresh",
            "second",
        ],
    )
    parser.add_argument("--arms", default="SRT")
    parser.add_argument("--limit", type=int, default=1)
    parser.add_argument("--gpus", default="6,7")
    parser.add_argument("--idle-seconds", type=int, default=60)
    parser.add_argument("--hours", type=float, default=6)
    a = parser.parse_args()
    assert set(a.arms) <= set(
        "SWUM"
        if a.phase == "score"
        else "WUM"
        if a.phase in ("controls", "control_probes")
        else ARMS
        if a.phase in ("train", "pilot", "eval")
        else (*ARMS, "A")
    )
    run(
        a.phase,
        a.arms,
        a.limit,
        set(map(int, a.gpus.split(","))),
        a.idle_seconds,
        a.hours,
    )
