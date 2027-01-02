"""Read only committed batches. An initialized batch is not a completed update."""

import os
import time
from experiments.hidden_confirm.progress import LABELS
from study import FIRST, LAST, RUN, read


def render(q):
    lines = [
        "# P0 · 四测、随机减量和首测分歧",
        "",
        f"北京时间 {q['time']} 更新。[方案](../../../experiments/signal_coverage/README_zh.md) · [配置](plan.json) · [调度记录](dispatch.log)",
        "",
        "每个种子从第 400 步续训到第 560 步。H 保留全部四测比较，L 随机保留与本批旧动态策略等量的比较，U 只保留首测有分歧的四测比较。每批固定做 512 次训练判题。",
        "",
        "| 种子 | 组 | 状态 | GPU | 已处理批次 | 最近一批配对 | 开发题已生成 |",
        "|---|---|---|---:|---:|---:|---:|",
    ]
    for job in q["jobs"]:
        s, a = job["seed"], job["arm"]
        root = RUN / str(s) / a
        p = read(root / "progress.json") if (root / "progress.json").exists() else {}
        label = LABELS[job["status"]]
        for f in ("result.json", "score.log", "train.log"):
            if (root / f).exists():
                label = f"[{label}]({s}/{a}/{f})"
                break
        done = p.get("step", FIRST - 1) - FIRST + 1
        n = sum(
            min(8, 93 - i) for i in range(0, 93, 8) if (root / f"dev-{i}.json").exists()
        )
        lines.append(
            f"| {s} | {a} | {label} | {job.get('gpu', '—')} | {done}/{LAST - FIRST + 1} | {p.get('groups', '—')} | {n}/93 |"
        )
    lines += [
        "",
        "只使用持续空闲的卡，同时最多训练两组。判题和审计在 CPU 上执行。第 401 步的共同采样和判题准备不计入已处理批次。",
    ]
    if (RUN / "RESULTS_zh.md").exists():
        lines += ["", "[查看 H−L、H−U 按题配对结果](RESULTS_zh.md)"]
    tmp = RUN / f".progress-{os.getpid()}"
    tmp.write_text("\n".join(lines) + "\n")
    tmp.replace(RUN / "PROGRESS_zh.md")


if __name__ == "__main__":
    while True:
        path = RUN / "queue.json"
        render(read(path))
        if (RUN / "RESULTS_zh.md").exists() or time.time() - path.stat().st_mtime > 180:
            break
        time.sleep(20)
