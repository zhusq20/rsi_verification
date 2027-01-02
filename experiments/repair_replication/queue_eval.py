"""Finite two-seed evaluation queue, one decoder per idle GPU plus CPU grading."""

import fcntl
import os
import subprocess
import time
from collections import Counter
from idle_run import devices, vacant
from selection import read, save, save_text
from freeze import RUNS, CACHE
from replica import ARMS, ENDPOINTS

ROOT = RUNS / "repair02"
SEEDS = (142, 242)
PANELS = {"p0": 586, "cf": 960, "supp": 502}
JOBS = [(s, a, p) for p in PANELS for a in ("WS", "Skip-S", "SS") for s in SEEDS]


def folder(s):
    return RUNS / f"p0-codecontests-replay-repair02-s{s}"


def destination(key):
    s, arm, p = key
    return folder(s) / "eval" / f"{p}_{arm}"


def spawn(key, g=None):
    s, a, p = key
    name = f"{p}_{a}"
    prefix = "decode" if g is not None else "grade"
    cmd = 'source experiments/repair_replication/env.sh "$1"; '
    if g is not None:
        cmd += 'exec /opt/conda/bin/python -B -u "$HR/on_card.py" "$3" "$WORK/env/bin/python" -B -u -m experiments.relapse.greedy_rx "$2"'
    else:
        cmd += 'exec /opt/conda/bin/python -B -u "$REP/grade_replica.py" "$2"'
    with (folder(s) / f"{prefix}-{name}.log").open("a") as out:
        proc = subprocess.Popen(
            ["bash", "-c", cmd, "eval", str(s), name, str(g)],
            stdin=subprocess.DEVNULL,
            stdout=out,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
    print(time.ctime(), prefix, key, g, proc.pid, flush=True)
    return proc


def status(active, failures):
    now = time.strftime("%F %T %Z")
    lines = [
        "# 142、242 两个续训种子的修复实验",
        "",
        now,
        "",
        "每个种子训练四段，各 100 批。W 从共同的第 200 批权重开始，结束后接 WS。SS 复用各自的 D300。Skip-S 跳过第一段。每份终点权重评测 2,048 个请求，数字仅计已核验的整套评测。",
        "",
        "| 种子 | 阶段 | 完成批数 | 权重回读 | 完成判分 | 正在评测 |",
        "|---|---|---:|---|---:|---|",
    ]
    total = 0
    graded = 0
    steps = {}
    for s in SEEDS:
        for arm in ARMS:
            path = folder(s) / arm
            done = (path / "complete.json").is_file()
            rec = path / "progress.json"
            count = (
                read(rec)["step"] - (200 if arm == "W" else 300) if rec.is_file() else 0
            )
            steps[f"{s}/{arm}"] = count
            total += count
            ready = sum(
                PANELS[p]
                for p in PANELS
                if (destination((s, arm, p)) / "summary.json").is_file()
            )
            graded += ready
            running = ", ".join(
                f"{p} GPU {g}" if g is not None else f"{p} 判题"
                for ((seed, a, p), stage), (proc, g) in active.items()
                if seed == s and a == arm
            )
            state = (
                "通过"
                if done
                else ("核验中" if count == 100 else "训练中" if count else "等待")
            )
            n = "—" if arm == "W" else f"{ready}/2048"
            lines.append(
                f"| {s} | [{arm}](../{folder(s).name}/{arm}.log) | {count}/100 | {state} | {n} | {running or '—'} |"
            )
    lines += [
        "",
        f"共完成训练 {total}/800 批，完成整套核验的评测回答 {graded}/12288 份。",
        "",
        "p0 为 293 道主评测题，cf 为 320 道换例及完整题面题，supp 为其中 251 道的补充评测。",
        "",
        "[评测日志](queue.log) · [种子 142](../"
        + folder(142).name
        + "/plan.json) · [种子 242](../"
        + folder(242).name
        + "/plan.json)",
    ]
    if failures:
        lines += ["", "重试记录 " + str(dict(failures))]
    save(
        ROOT / "status.json",
        dict(
            time=now,
            steps=steps,
            graded=graded,
            total=total,
            pid=os.getpid(),
            active={str(k): [proc.pid, g] for k, (proc, g) in active.items()},
            failures={str(k): v for k, v in failures.items()},
        ),
    )
    save_text(ROOT / "PROGRESS_zh.md", "\n".join(lines) + "\n")
    return graded == 12288 and total == 800 and not active


def main():
    ROOT.mkdir(exist_ok=True)
    guard = (CACHE.parent / "repair02-queue.lock").open("a")
    fcntl.flock(guard, fcntl.LOCK_EX | fcntl.LOCK_NB)
    active = {}
    failures = Counter()
    idle = set()
    while True:
        for k, (proc, g) in list(active.items()):
            if proc.poll() is None:
                continue
            del active[k]
            dest = destination(k[0]) / (
                "done.json" if k[1] == "decode" else "summary.json"
            )
            if proc.returncode or not dest.exists():
                failures[k] += 1
                print("exit", k, proc.returncode, "attempt", failures[k], flush=True)
        if status(active, failures):
            break
        if any(v >= 3 for v in failures.values()):
            print("Check failures before restarting", failures, flush=True)
            return 1
        if not any(
            (folder(s) / a / "complete.json").is_file()
            for s in SEEDS
            for a in ENDPOINTS
        ):
            time.sleep(15)
            continue
        try:
            cards = devices()
        except subprocess.SubprocessError:
            time.sleep(10)
            continue
        # Keep each W GPU clear for its immediate WS continuation.
        reserved = {
            i
            for i, s in enumerate(SEEDS, 1)
            if not (folder(s) / "WS/complete.json").is_file()
        }
        free = (
            {i for i in range(1, 7) if i in cards and vacant(cards[i])}
            - reserved
            - {g for proc, g in active.values()}
        )
        options = sorted(idle & free)
        idle = free
        for key in JOBS:
            s, a, p = key
            if not (folder(s) / a / "complete.json").is_file():
                continue
            dest = destination(key)
            if (dest / "summary.json").exists():
                continue
            d = (key, "decode")
            cpu = (key, "grade")
            if not (dest / "done.json").exists() and d not in active:
                if not options:
                    continue
                g = options.pop(0)
                active[d] = (spawn(key, g), g)
                idle.discard(g)
            if cpu not in active and sum(g is None for _, g in active.values()) < 5:
                active[cpu] = (spawn(key), None)
        time.sleep(10)
    print("ALL SCORED", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
