"""Monitor training. An explicit priority flag enables the one-time P2 handoff."""

import fcntl
import json
import math
import os
import shutil
import subprocess
import sys
import time
import traceback
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

from after import running
from design import ROOT, LOCAL, BUDGET, SEEDS, dump

HERE = Path(__file__).resolve().parent
SNAP = ROOT / "HEALTH.json"
EVENTS = ROOT / "incidents.jsonl"


def event(**kwargs):
    with EVENTS.open("a") as log:
        print(
            json.dumps(dict(time=time.time(), **kwargs), ensure_ascii=False), file=log
        )


def read(path):
    return json.loads(path.read_text())


def tail(label):
    with (ROOT / f"{label}.log").open("rb") as f:
        f.seek(max(0, os.fstat(f.fileno()).st_size - 8192))
        return f.read().decode(errors="replace")


def live(label):
    return running(int((ROOT / f"{label}.pid").read_text()))


def cards():
    out = subprocess.check_output(
        [
            "nvidia-smi",
            "--query-gpu=index,memory.used,utilization.gpu,temperature.gpu,ecc.errors.uncorrected.volatile.total",
            "--format=csv,noheader,nounits",
        ],
        timeout=12,
        text=True,
    )
    return [
        dict(
            zip(
                ["gpu", "MiB", "util", "temp_C", "ecc"],
                map(int, line.split(",")),
                strict=True,
            )
        )
        for line in out.splitlines()
    ]


def restart(name, script, args, device):
    marker = ROOT / f"{name}.retries"
    retries = int(marker.read_text()) if marker.exists() else 0
    if retries >= 2 or live(name):
        return
    marker.write_text(str(retries + 1))
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=device)
    with (ROOT / f"{name}.log").open("a") as log:
        print("Restarting", script, time.time(), file=log, flush=True)
        p = subprocess.Popen(
            [env["JUDGE_PY"], str(HERE / script), *args],
            env=env,
            stdin=subprocess.DEVNULL,
            stdout=log,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
    (ROOT / f"{name}.pid").write_text(str(p.pid))
    event(action="restarted", worker=name, pid=p.pid)


def snapshot(priority=False):
    now = time.time()
    alerts = []
    gpu = cards()
    if len(gpu) != 8 or any(g["ecc"] for g in gpu):
        alerts.append("GPU count or ECC")
    free = {
        str(path): round(shutil.disk_usage(path).free / 2**30, 1)
        for path in (ROOT, LOCAL, Path("/tmp"))
    }
    if min(free.values()) < 32:
        alerts.append("disk space low")
    paused = (ROOT / "P1_PAUSED.json").exists()
    p1 = [f for f in ROOT.glob("*/p1/*") if not paused or (f / "worker.json").exists()]
    p2 = list(ROOT.glob("*/p2/*"))
    active = {}
    counts = {"p1": 0, "p2": 0, "evaluated": 0}
    for folder in p1 + p2:
        kind = folder.parent.name
        if (folder / "complete.json").exists():
            counts[kind] += 1
            continue
        path = folder / "progress.json"
        if not path.exists():
            if now - folder.stat().st_mtime > 1000:
                alerts.append(f"{folder.name} stalled at start")
            continue
        r = read(path)
        age = round(now - r["end"])
        name = str(folder.relative_to(ROOT))
        active[name] = dict(step=r["step"], seconds_since_step=age)
        if kind == "p1":
            bound = BUDGET * math.ceil(r["step"] * r["batch"] / 512) / 4
            if (
                (r["max_spent"] or 0) > bound + 1e-9
                or not math.isfinite(r["update_norm"])
                or r["answers"] != r["batch"] * 4
            ):
                alerts.append(f"{name} invalid budget, norm or count")
        elif (
            r["answers"] != 128
            or (r["updated"] and not r.get("replicas_match"))
            or not math.isfinite(r["norm"])
        ):
            alerts.append(f"{name} replica, norm or count")
        if age > max(240, 5 * r["seconds"], r.get("batch", 32) * 2):
            alerts.append(f"{name} stalled")
    evaluated = []
    for folder in (
        ([] if paused else p1) + p2 + [ROOT / str(seed) / "base" for seed in SEEDS]
    ):
        dest = folder / "evaluation"
        if (dest / "complete.json").exists():
            counts["evaluated"] += 1
            continue
        if dest.exists():
            prog = dest / "progress.json"
            age = round(now - (prog if prog.exists() else dest).stat().st_mtime)
            evaluated.append(
                dict(
                    job=str(folder.relative_to(ROOT)),
                    generated=read(prog)["generated"] if prog.exists() else 0,
                    age_s=age,
                )
            )
            if age > 900:
                alerts.append(f"{folder} evaluation stalled")
    complete = counts == dict(p1=54, p2=6, evaluated=62)
    if paused:
        complete = counts["p2"] == 6 and counts["evaluated"] == 8
        if priority and not complete:
            from priority import schedule

            schedule(gpu, alerts, read, tail)
    if not complete or not (ROOT / "metrics.json").exists():
        if not live("monitor"):
            alerts.append("monitor exited")
            restart("monitor", "report.py", ["--watch"], "")
        elif now - (ROOT / "PROGRESS_zh.md").stat().st_mtime > 240:
            alerts.append("report stalled")
    for g in [] if paused else gpu:
        i = g["gpu"]
        label = f"p1-{i}" if i < 4 else "p2-42" if i < 6 else "p2-137"
        trainer = live(label)
        drained = (
            "TRAINING QUEUE DRAINED" in tail(label)
            if i < 4
            else (ROOT / label[3:] / "p2" / "switch" / "complete.json").exists()
        )
        ev = f"eval-{i}"
        if not trainer and not drained:
            alerts.append(label + " training exited")
        if not live(ev) and "EVALUATION QUEUE DRAINED" not in tail(ev) and not complete:
            alerts.append(ev + " exited")
            if trainer or (drained and g["MiB"] < 200):
                restart(ev, "after.py", [str(i)], str(i))
        g["phase"] = "training" if trainer else "evaluation" if live(ev) else "released"
    return dict(
        timestamp=datetime.now(ZoneInfo("Asia/Shanghai")).isoformat(timespec="seconds"),
        counts=counts,
        p1_paused=paused,
        target=8 if paused else 62,
        active=active,
        evaluations=evaluated,
        gpus=gpu,
        free_GiB=free,
        alerts=sorted(set(alerts)),
        complete=complete,
    )


def watch():
    with (LOCAL / "health.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        (ROOT / "health.process").write_text(str(os.getpid()))
        previous = None
        while True:
            try:
                data = snapshot(priority="--p2-priority" in sys.argv)
                dump(SNAP, data)
                if previous != data["alerts"]:
                    if previous or data["alerts"]:
                        event(alerts=data["alerts"])
                    previous = data["alerts"]
                if (
                    data["complete"]
                    and (ROOT / "metrics.json").exists()
                    and len(read(ROOT / "metrics.json")) == data["target"]
                ):
                    return
            except Exception:
                traceback.print_exc()
            time.sleep(30)


if __name__ == "__main__":
    watch()
