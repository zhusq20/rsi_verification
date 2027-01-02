"""Read only committed steps and fully scored endpoints."""

from study import RUN, LAST, read, ref

LABELS = {
    "queued": "等空卡",
    "loading": "加载权重",
    "running": "训练中",
    "dev": "生成开发集回答",
    "scoring": "判题与审计",
    "error": "异常",
    "complete": "完成",
}


def render(queue):
    lines = [
        "# Group8 与 Pair8 在线实验",
        "",
        f"北京时间 {queue['time']} · [配置](plan.json) · [日志](dispatch.log) · [实验说明](../../../experiments/verified_group/README_zh.md)",
        "",
        "从发布权重开始。首批回答已完成判题，只有完成训练器处理的批次才计入进度。每批最多 128 次训练查询，最多占两张空闲卡。",
        "",
        "| 种子 | 方法 | 状态 | GPU | 批次 | 最近一批查询 | 有更新的题 | 正例 | 开发集 Pass@1 | 同种子单测 GRPO |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for j in queue["jobs"]:
        s, a = j["seed"], j["arm"]
        root = RUN / str(s) / a
        label = LABELS[j["status"]]
        log = "score.log" if (root / "score.log").exists() else "train.log"
        if (root / log).exists():
            label = f"[{label}]({s}/{a}/{log})"
        p = read(root / "progress.json") if (root / "progress.json").exists() else {}
        dev = "—"
        if (root / "dev_result.json").exists():
            d = read(root / "dev_result.json")["dev"]
            dev = f"[{d['pass1']:.2%}]({s}/{a}/dev_result.json)"
        base = read(ref(s, "rotate") / "result.json")["dev"]["pass1"]
        lines.append(
            f"| {s} | {a} | {label} | {j.get('gpu', '—')} | {p.get('step', 0)}/{LAST} | {p.get('calls', '—')} | {p.get('groups', '—')} | {p.get('positive', '—')} | {dev} | {base:.2%} |"
        )
    lines += [
        "",
        "开发集 93 题，每题 16 答，十测全过计成功。只在训练结束后评测。训练题与开发题分离，开发题曾用于离线回放。",
    ]
    if (RUN / "RESULTS_zh.md").exists():
        lines += ["", "[查看完整配对结果与区间](RESULTS_zh.md)"]
    tmp = RUN / "progress.tmp"
    tmp.write_text("\n".join(lines) + "\n")
    tmp.replace(RUN / "PROGRESS_zh.md")
