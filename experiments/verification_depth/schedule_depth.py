"""Join shared K=4 runs read-only. Use the same per-device locks and guard as the main study."""

import fcntl
import os
import subprocess
import time

import dispatch
from study import CACHE, CPU, LAST, RUN, SEEDS, SHARED, read, source, verify, write

JOBS = [(seed, k) for seed in SEEDS for k in (1, 8, 2, 4)]


def render(records):
    lines = [
        "# 主线实验二 · 逐题验证深度",
        "",
        f"北京时间 {time.strftime('%Y-%m-%d %H:%M:%S')} 更新。每批 32 题，每题四答，最多 128 次判题。批次包含跳过更新的情况。",
        "",
        "[实验说明](../../../experiments/verification_depth/README_zh.md) · [冻结配置](plan.json) · [离线回放](replay/summary.csv) · [共享四测队列](../hidden-confirm-zero-01/PROGRESS_zh.md) · [调度记录](dispatch.log)",
        "",
        "| 种子 | 深度 | 状态 | GPU | 训练批次 | 最近一批查询 | 最近一批配对 |",
        "|---|---|---|---|---|---|---|",
    ]
    labels = dict(
        queued="等待空闲 GPU",
        loading="加载权重",
        running="训练中",
        dev="开发集生成",
        scoring="开发评测与正样本审计",
        complete="已完成",
        error="异常",
        shared="原队列排队",
        stale="请检查原队列",
    )
    for x in sorted(records, key=lambda v: (v["seed"], v["depth"])):
        s, k = x["seed"], x["depth"]
        desc = labels[x["status"]]
        path = RUN / str(s) / f"sequential{k}"
        if (path / "evaluate.log").exists():
            desc = f"[{desc}]({s}/sequential{k}/evaluate.log)"
        elif (source(s, k) / "train.log").exists():
            desc = f"[{desc}](../{source(s, k).parents[1].name}/{s}/sequential{k}/train.log)"
        lines.append(
            f"| {s} | {k} | {desc} | {x.get('gpu', '—')} | {x['step']}/{LAST} | {x.get('calls', '—')} | {x.get('groups', '—')} |"
        )
    lines += [
        "",
        "只有四测由原队列训练，全部分支均从原始权重开始。训练完成后单独审计并重判正样本，十测全过只作为可靠学习机会的代理指标。",
    ]
    if (RUN / "RESULTS_zh.md").exists():
        lines += ["", "[八个分支的终点评测](RESULTS_zh.md)"]
    tmp = RUN / "PROGRESS.tmp"
    tmp.write_text("\n".join(lines) + "\n")
    tmp.replace(RUN / "PROGRESS_zh.md")


def main():
    verify()
    lock = (CACHE / "dispatch.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    active = {}
    failed = {}
    idle = {}
    print(time.ctime(), os.getpid(), JOBS, flush=True)
    while True:
        for job, (gpu, p) in list(active.items()):
            rc = p.poll()
            if rc is not None:
                del active[job]
                print(time.ctime(), "exit", job, gpu, rc, flush=True)
                if rc and (gpu == "cpu" or rc not in (-9, 75)):
                    failed[job] = rc
        try:
            cards = dispatch.devices()
        except (OSError, subprocess.SubprocessError):
            cards = {}
        now = time.time()
        idle = {
            g: idle.get(g, now)
            for g, c in cards.items()
            if dispatch.vacant(c) and g not in {gpu for gpu, _ in active.values()}
        }
        q = SHARED / "queue.json"
        orig = {r["seed"]: r for r in read(q)["jobs"] if r["arm"] == "sequential4"}
        records = []
        for job in JOBS:
            s, k = job
            arm = f"sequential{k}"
            out = RUN / str(s) / arm
            root = source(s, k)
            r = dict(seed=s, depth=k, step=0, status="queued")
            records.append(r)
            if (root / "progress.json").exists():
                p = read(root / "progress.json")
                r.update({key: p[key] for key in ("step", "groups", "calls")})
            if (out / "depth.json").exists():
                r.update(status="complete")
                continue
            if job in failed:
                r.update(status="error", code=failed[job])
                continue
            ready = (root / ("result.json" if k == 4 else "generated.json")).exists()
            if k == 4 and not ready:
                src = orig[s]
                status = src["status"]
                if status == "queued":
                    status = "shared"
                if now - q.stat().st_mtime > 180:
                    status = "stale"
                r.update(status=status, gpu=src.get("gpu", "—"))
                continue
            if job not in active:
                busy = [g for g, p in active.values()]
                if ready and "cpu" not in busy:
                    out.mkdir(parents=True, exist_ok=True)
                    with (out / "evaluate.log").open("a") as log:
                        p = subprocess.Popen(
                            [CPU, "-u", "-m", "evaluate", str(s), str(k)],
                            stdin=subprocess.DEVNULL,
                            stdout=log,
                            stderr=subprocess.STDOUT,
                        )
                    active[job] = ("cpu", p)
                    print(time.ctime(), "evaluate", job, p.pid, flush=True)
                elif not ready and sum(g != "cpu" for g in busy) < 2:
                    assert k != 4
                    for g, start in list(idle.items()):
                        if now - start < 15:
                            continue
                        idle.pop(g)
                        proc = dispatch.start((s, arm), g)
                        if proc is not None:
                            active[job] = (g, proc)
                            break
            if job in active:
                gpu, proc = active[job]
                r.update(
                    gpu=gpu,
                    pid=proc.pid,
                    status="scoring"
                    if gpu == "cpu"
                    else "dev"
                    if (root / "trained.json").exists()
                    else "running"
                    if r["step"]
                    else "loading",
                )
            elif ready:
                r.update(status="scoring")
        write(
            RUN / "queue.json",
            dict(pid=os.getpid(), time=time.ctime(), jobs=records, idle=list(idle)),
        )
        complete = all(x["status"] == "complete" for x in records)
        if complete:
            subprocess.run([CPU, "-u", "-m", "evaluate"], check=True)
        render(records)
        if complete:
            return
        if (
            not active
            and failed
            and all(r["status"] in ("complete", "error") for r in records)
        ):
            raise RuntimeError(failed)
        time.sleep(8)


if __name__ == "__main__":
    main()
