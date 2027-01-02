"""Audit both WW continuations first, then generate and score only the frozen jobs."""

from collections import Counter
import fcntl
import os
from pathlib import Path
import subprocess
import sys
import time

from freeze import CACHE
from idle_run import devices, vacant
from io_rx import DIR, HERE, EV, JOBS, location, plan, receipt
from selection import read, save, save_text

TRAIN = {str(s): location(f"{s}_WW")[0] for s in (142, 242)}
DECODE = "done.json"
GRADE = "summary.json"
AUDIT = {s: HERE / f"results/training-{s}.json" for s in TRAIN}


def launch(key, stage, gpu):
    cmd = [sys.executable, "-B", "-u"]
    if stage == "audit":
        cmd = [
            "bash",
            "-c",
            'source experiments/ww_repair/env.sh "$1"; exec /opt/conda/bin/python -B -u "$WW_DIR/verify_ww.py"',
            "audit",
            key,
        ]
    elif stage == "decode":
        cmd.extend(
            [
                os.environ["HR"] + "/on_card.py",
                str(gpu),
                os.environ["WORK"] + "/env/bin/python",
                "-B",
                "-u",
                "-m",
                "experiments.relapse.greedy_rx",
                key,
            ]
        )
    else:
        assert stage == "grade"
        cmd.extend([str(HERE / "grade_ww.py"), key])
    with (DIR / f"{stage}-{key}.log").open("a") as log:
        p = subprocess.Popen(
            cmd,
            stdin=subprocess.DEVNULL,
            stdout=log,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
    print(time.ctime(), stage, key, gpu, p.pid, flush=True)
    return p, gpu


def progress(active, failures, n):
    ts = time.strftime("%F %T %Z")
    lines = [
        "# 两个 WW 分支与同题评测",
        "",
        ts,
        "",
        "| 种子 | 训练批次 | 权重回读 | 训练核验 |",
        "|---|---:|---|---|",
    ]
    steps = {}
    for s, root in TRAIN.items():
        steps[s] = read(root / "WW/progress.json")["step"] - 300
        done = (root / "WW/complete.json").exists()
        state = (
            "通过"
            if AUDIT[s].exists()
            else "核对中"
            if (s, "audit") in active
            else "等待"
        )
        lines.append(
            f"| [{s}](../{root.name}/WW.log) | {steps[s]}/100 | {'通过' if done else '等待'} | {state} |"
        )
    lines.extend(
        [
            "",
            "每份权重评测 174 题，每题单样例和双样例各两版。只累计经整套核验的回答。",
            "",
            "| 权重 | 生成 | 判题及代码核验 |",
            "|---|---|---|",
        ]
    )
    scored = decoded = 0
    for name in JOBS:
        gen = active.get((name, "decode"))
        ok = (EV / name / GRADE).exists()
        done = (EV / name / DECODE).exists()
        scored += n * ok
        decoded += n * done
        genstate = "完成" if done else f"GPU {gen[1]}" if gen else "等待"
        grade = "完成" if ok else "进行中" if (name, "grade") in active else "等待"
        lines.append(f"| {name} | {genstate} | {grade} |")
    lines.extend(
        [
            "",
            f"训练 {sum(steps.values())}/200 批，生成完成 {decoded}/{n * len(JOBS)} 份，判分核验完成 {scored}/{n * len(JOBS)} 份。",
            "",
            "[预定方案](../../../experiments/ww_repair/METHOD_zh.md) · [任务清单](evaluation-plan.json) · [运行日志](queue.log)",
        ]
    )
    if failures:
        lines.extend(["", "重试记录 " + str(dict(failures))])
    save_text(DIR / "PROGRESS_zh.md", "\n".join(lines) + "\n")
    save(
        DIR / "status.json",
        dict(
            time=ts,
            steps=steps,
            decoded=decoded,
            scored=scored,
            jobs={f"{s}/{k}": [proc.pid, g] for (s, k), (proc, g) in active.items()},
            failures={str(k): v for k, v in failures.items()},
        ),
    )
    return scored == n * len(JOBS) and not active


def main():
    lock = (CACHE.parent / "ww01-queue.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    assert Path.cwd() == HERE.parents[1]
    n = plan()["requests"]
    active = {}
    idle = set()
    failures = Counter()
    checked = False
    while True:
        for key, (p, g) in list(active.items()):
            if p.poll() is None:
                continue
            del active[key]
            name, stage = key
            marker = (
                AUDIT[name]
                if stage == "audit"
                else EV / name / (GRADE if stage == "grade" else DECODE)
            )
            if p.returncode or not marker.exists():
                failures[key] += 1
                print(
                    time.ctime(), key, p.returncode, "failed", failures[key], flush=True
                )
        if progress(active, failures, n):
            print(time.ctime(), "ALL VERIFIED", flush=True)
            return 0
        if any(v >= 3 for v in failures.values()):
            if not active:
                return 1
            time.sleep(8)
            continue
        if not checked:
            for seed, root in TRAIN.items():
                k = (seed, "audit")
                if (
                    (root / "WW/complete.json").exists()
                    and not AUDIT[seed].exists()
                    and k not in active
                ):
                    active[k] = launch(*k, None)
            if active or not all(f.exists() for f in AUDIT.values()):
                time.sleep(10)
                continue
            for job in JOBS:
                receipt(job)
            checked = True
            print(time.ctime(), "Both WW verified. Starting evaluation.", flush=True)
        try:
            cards = devices()
        except subprocess.SubprocessError:
            time.sleep(8)
            continue
        free = {i for i, v in cards.items() if vacant(v)} - {
            g for _, g in active.values()
        }
        available = sorted(free & idle)
        idle = free
        for name in JOBS:
            if (EV / name / GRADE).exists():
                continue
            d = (name, "decode")
            c = (name, "grade")
            if d not in active and not (EV / name / DECODE).exists() and available:
                g = available.pop(0)
                idle.discard(g)
                active[d] = launch(*d, g)
            if (
                c not in active
                and (EV / name / "batch-0000.jsonl").exists()
                and sum(g is None for _, g in active.values()) < 6
            ):
                active[c] = launch(*c, None)
        time.sleep(8)


if __name__ == "__main__":
    raise SystemExit(main())
