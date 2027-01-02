"""A read-only view of the dispatcher and committed train steps."""

import os
import time
from study import FIRST, LAST, RUN, read

LABELS = {
    "paused": "已暂停，等待主实验",
    "deferred": "主实验后排队",
    "queued": "排队",
    "loading": "加载权重",
    "running": "训练中",
    "dev": "生成开发集回答",
    "scoring": "开发集判题与独立审计",
    "complete": "完成",
    "error": "异常，查看日志",
}
NAMES = {
    "confirm4": "动态四测复核",
    "rotate": "轮换单测 GRPO",
    "matched": "等量单测配对",
    "sequential4": "逐题四测",
}


def render(queue):
    lines = [
        "# 动态四测复核在线实验 · "
        + ("原始 Qwen3-1.7B 主实验" if FIRST == 1 else "第 400 步续训对照"),
        "",
        f"调度器最近更新于 {queue['time']}（北京时间）。[实验说明](../../../experiments/hidden_confirm/README_zh.md) · [冻结配置](plan.json) · [调度日志](dispatch.log)",
        "",
        f"每个分支从第 {FIRST - 1} 步开始，训练 {LAST - FIRST + 1} 步。进度按已完成的批次统计，包括无合格对而跳过更新的批次。训练查询上限为每批 128 次。",
        "",
        "| 种子 | 分支 | 状态 | GPU | 已完成批次 | 最近一批查询 | 最近一批有更新的题数 | 最近一批正权重数 |",
        "|---|---|---|---:|---:|---:|---:|---:|",
    ]
    if FIRST == 1:
        lines[3:3] = [
            "[第 400 步续训对照](../hidden-confirm-01/PROGRESS_zh.md)排在主实验完成之后。",
            "",
        ]
    elif queue.get("after"):
        lines[3:3] = [
            "[原始模型主实验](../hidden-confirm-zero-01/PROGRESS_zh.md)优先。已完成的批次和优化器状态会保留。",
            "",
        ]
    for x in queue["jobs"]:
        seed, arm = x["seed"], x["arm"]
        root = RUN / str(seed) / arm
        label = LABELS[x["status"]]
        if (root / "train.log").exists():
            label = f"[{label}]({seed}/{arm}/{'score' if x['status'] == 'scoring' or (root / 'score.log').exists() else 'train'}.log)"
        p = read(root / "progress.json") if (root / "progress.json").exists() else {}
        done = p.get("step", FIRST - 1) - FIRST + 1
        lines.append(
            f"| {seed} | {NAMES[arm]} | {label} | {x.get('gpu', '—')} | {done}/{LAST - FIRST + 1} | {p.get('calls', '—')} | {p.get('groups', '—')} | {p.get('positive', '—')} |"
        )
    lines += [
        "",
        "每个分支完成训练和开发集生成后，单独判题并审计正权重回答。上表只显示运行状态，无法从配对数量推断新题表现。",
    ]
    if (RUN / "RESULTS_zh.md").exists():
        lines += ["", "[查看按题配对的开发集结果和错误强化率](RESULTS_zh.md)"]
    out = RUN / "PROGRESS_zh.md"
    temp = out.with_suffix(f".{os.getpid()}.tmp")
    temp.write_text("\n".join(lines) + "\n")
    temp.replace(out)


if __name__ == "__main__":
    while True:
        if (RUN / "queue.json").exists():
            q = read(RUN / "queue.json")
            render(q)
            if (RUN / "RESULTS_zh.md").exists():
                break
            if time.time() - (RUN / "queue.json").stat().st_mtime > 180:
                break
        time.sleep(30)
