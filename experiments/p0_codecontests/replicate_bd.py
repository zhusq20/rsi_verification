"""Run B/D replications on available GPUs. Resume from completed files and local state."""

from collections import Counter
import argparse
import fcntl
import os
import shutil
import subprocess
import sys
import time

from protocol import HERE, OUT, WORK, CACHE, read, sha, save
from queue_run import idle

SEEDS = (142, 242)
ARMS = "BD"
QUEUE = OUT.parent / "p0-codecontests-bd01"
ARCHIVE = HERE / "bd_replications"
assert OUT.name == "p0-codecontests-01"


def dest(s):
    return OUT if s == 42 else QUEUE.with_name(QUEUE.name + f"-s{s}")


def environment(s, gpu=""):
    path = str(dest(s))
    return dict(
        os.environ,
        OUT=path,
        PAIRS=path,
        SOURCE_SPLIT=path,
        RSI_TRAIN_SEED=str(s),
        CUDA_VISIBLE_DEVICES=str(gpu),
    )


def prepare():
    QUEUE.mkdir(exist_ok=True)
    assert sha(OUT / "plan.json") == sha(HERE / "plan.json")
    plans = {"42": sha(OUT / "plan.json")}
    for s in SEEDS:
        root = dest(s)
        if (
            not (root / "plan.json").exists()
            or not (WORK / root.name / "start.pt").is_file()
        ):
            subprocess.run(
                [sys.executable, str(HERE / "protocol.py")],
                env=environment(s),
                check=True,
            )
        plan = read(root / "plan.json")
        assert plan == read(ARCHIVE / f"seed-{s}.json")
        assert plan["seed"] == s and list(plan["arms"]) == list(ARMS)
        assert sha(root / "schedule.jsonl") == plan["continuation_schedule_sha256"]
        plans[str(s)] = sha(root / "plan.json")
    config = dict(
        plans=plans,
        seeds=list(SEEDS),
        original=42,
        arms=ARMS,
        endpoint=400,
        process=300,
        primary="D minus B; lower rate of confirmed hard-coding on 77 tasks; higher all-tests pass rate on 214 full prompts.",
        analysis="Fixed shared step-200 prefix. Report each continuation seed and equal-weight new-seed and three-seed means. Resample paired tasks jointly over seeds. Keep failures in denominator.",
        review="Reuse exact previously reviewed hashes, mask new pairs for source review and rerun interventions. Report unclear separately.",
    )
    for f in (ARCHIVE / "plan.json", QUEUE / "plan.json"):
        if f.exists():
            assert read(f) == config
        else:
            save(f, config)


def jobs():
    for s in SEEDS:
        for a in ARMS:
            yield f"{s}-{a}", s, a, "continue_rl.py", [a], dest(s) / a / "complete.json"
    for step in (400, 300):
        if step == 300:
            for s in (42, *SEEDS):
                for a in ARMS:
                    yield (
                        f"{s}-{a}-fresh",
                        s,
                        a,
                        "bd_fresh.py",
                        [a, "400"],
                        QUEUE / "fresh" / f"{s}-{a}" / "summary.json",
                    )
        for s in SEEDS:
            for a in ARMS:
                yield (
                    f"{s}-{a}-{step}",
                    s,
                    a,
                    "evaluate_p0.py",
                    [a, str(step)],
                    dest(s) / "evaluation" / f"{a}-{step}" / "summary.json",
                )


def status(active, failed, stage, ready):
    data = {}
    lines = [
        "# B、D 配对复现实验",
        "",
        time.strftime("%F %T %Z") + " · " + stage,
        "",
        "|种子|分支|训练到|第 400 步评测批数|第 300 步评测批数|",
        "|---|---|---:|---:|---:|",
    ]
    for s in SEEDS:
        for a in ARMS:
            p = dest(s) / a / "progress.json"
            last = read(p)["step"] if p.exists() else 200
            ev = {
                str(t): len(
                    list((dest(s) / "evaluation" / f"{a}-{t}").glob("part-*.jsonl"))
                )
                for t in (400, 300)
            }
            data[f"{s}-{a}"] = dict(step=last, evaluated=ev)
            lines.append(f"|{s}|{a}|{last}/400|{ev['400']}/8|{ev['300']}/8|")
    running = {k: dict(gpu=g, pid=p.pid) for k, (g, p) in active.items()}
    save(
        QUEUE / "status.json",
        dict(
            updated=time.strftime("%F %T %Z"),
            stage=stage,
            pid=os.getpid(),
            running=running,
            progress=data,
            failures=dict(failed),
            available=sorted(ready),
        ),
    )
    lines.extend(
        [
            "",
            "第 200 步为共同起点，201 至 400 步为本次训练。每个检查点共 8 批、368 份程序。",
            "",
            " · ".join(f"{k} 在 GPU {v['gpu']}" for k, v in running.items()),
            "",
            "[调度状态](status.json) · [运行日志](queue.log) · [配对方案](plan.json)",
        ]
    )
    f = QUEUE / "PROGRESS_zh.md"
    tmp = f.with_suffix(".tmp")
    tmp.write_text("\n".join(lines) + "\n")
    tmp.replace(f)


def capacity():
    try:
        data = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=index,memory.free",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            timeout=15,
        )
        return {
            int(i)
            for i, mb in (line.split(",") for line in data.splitlines())
            if int(mb) >= 110 * 1024
        }
    except (ValueError, subprocess.SubprocessError) as e:
        print(time.ctime(), e, flush=True)
        return set()


def run(limit, share):
    QUEUE.mkdir(exist_ok=True)
    lock = (QUEUE / "queue.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    prepare()
    work = list(jobs())
    active = {}
    failed = Counter()
    retry = {}
    last = set()
    print(time.ctime(), "scheduler started", os.getpid(), limit, flush=True)
    while True:
        for key, (gpu, proc) in list(active.items()):
            code = proc.poll()
            if code is None:
                continue
            print(time.ctime(), key, "exit", code, flush=True)
            del active[key]
            target = next(j[-1] for j in work if j[0] == key)
            if code or not target.is_file():
                failed[key] += 1
                retry[key] = time.time() + 90
        empty = idle()
        now = capacity() if share else empty
        free = sorted(
            (now & last) - {g for g, p in active.values()},
            key=lambda g: (g not in empty, -g),
        )
        last = now
        for key, s, a, script, args, target in work:
            if not free or len(active) >= limit:
                break
            if (
                key in active
                or target.is_file()
                or failed[key] >= 3
                or time.time() < retry.get(key, 0)
            ):
                continue
            d = dest(s)
            training = len(args) == 1
            if training:
                if a != "B" and not (d / "shared-201.jsonl").exists():
                    if f"{s}-B" in active:
                        break
                    continue
                if shutil.disk_usage(CACHE.parent).free < 45 * 2**30:
                    continue
            elif not (d / a / f"verified-{args[1]}.json").is_file():
                continue
            gpu = free.pop(0)
            exe = os.environ["SLIME_PY"] if training else str(WORK / "env/bin/python")
            with (QUEUE / f"{key}.log").open("a") as log:
                p = subprocess.Popen(
                    [exe, "-u", str(HERE / script), *args],
                    env=environment(s, gpu),
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    pass_fds=(lock.fileno(),),
                )
            active[key] = (gpu, p)
            print(time.ctime(), key, "GPU", gpu, "pid", p.pid, flush=True)
        complete = all(j[-1].is_file() for j in work)
        if complete and not active:
            status(active, failed, "核验训练记录", free)
            for s in SEEDS:
                subprocess.run(
                    [sys.executable, str(HERE / "monitor.py")],
                    env=environment(s),
                    check=True,
                )
            status(active, failed, "训练和评测完成，待汇总复核", free)
            return
        if not active and any(n >= 3 for n in failed.values()):
            status(active, failed, "需检查任务日志", free)
            raise RuntimeError(failed)
        status(active, failed, "训练或评测中" if active else "等待可用 GPU", free)
        time.sleep(10)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["prepare", "run"])
    parser.add_argument("--limit", type=int, choices=(1, 2), default=2)
    parser.add_argument("--share", action="store_true")
    args = parser.parse_args()
    if args.action == "prepare":
        prepare()
    else:
        run(args.limit, args.share)
