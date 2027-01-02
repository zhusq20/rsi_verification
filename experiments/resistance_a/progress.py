"""Show completed online batches and the first fully scored paired contrasts."""

import os
import sys
import time

from experiments.hidden_confirm.progress import LABELS
from study import FIRST, LAST, P0, PAIRS, SEEDS, RUN, read, CHECKS

NAMES = {
    "rotate": "轮换单测 GRPO",
    "confirm4": "动态四测",
    "sequential1": "逐题单测",
    "sequential4": "逐题四测",
}


def contrast(seed, pair):
    from analyze import paired_delta
    from study import file, job_spec

    ids = list(file("train-prompts.json"))
    results = {}
    for h in pair:
        for s in "AB":
            arm = f"{h}_{s}"
            result = read(RUN / str(seed) / arm / "result.json")
            assert result["job"] == job_spec(seed, arm)
            results[h, s] = result["panel"]
    cells = []
    for t in CHECKS[1:]:
        weak, strong = [
            paired_delta(results[h, "A"], results[h, "B"], t, ids) for h in pair
        ]
        cells.append(f"{(weak - strong).mean() * 100:+.2f}")
    return (
        f"| {seed} | {NAMES[pair[0]]} 减 {NAMES[pair[1]]} | " + " | ".join(cells) + " |"
    )


def render(q, partial):
    status = {
        **LABELS,
        "loading": "载入与挑战前采样",
        "running": "续训与阶段采样",
        "scoring": "独立审计中",
    }
    total = LAST - FIRST + 1
    done = sum(x.get("step", FIRST - 1) - FIRST + 1 for x in q["jobs"])
    completed = {(j["seed"], j["arm"]) for j in q["jobs"] if j["status"] == "complete"}
    lines = [
        "# 实验 A · 弱验证下的抗性",
        "",
        f"北京时间 {q['time']} 更新。[设计](../../../experiments/resistance_a/README_zh.md) · [起点开发集](BASELINE_zh.md) · [冻结计划](plan.json) · [调度记录](dispatch.log)",
        "",
        f"已核验 8 个第 800 步检查点。已处理 {done}/{len(q['jobs']) * total} 批，完成独立审计 {len(completed)}/{len(q['jobs'])} 个分支。起点开发集统计不计入续训进度。",
        "",
        (
            "[P0](../signal-coverage-p0-01/PROGRESS_zh.md) 优先。保留 5、7 号卡及 P0 在用卡。仅当 P0 双卡在跑且另有持续空闲卡时，最多启动一个续训分支。"
            if not (P0 / "RESULTS_zh.md").exists()
            else f"P0 已完成，最多使用两张连续空闲至少 {q['idle_seconds']} 秒的卡。"
        ),
        "",
        "| 种子 | 训练历史 | 给分测试 | 状态 | GPU | 已处理批次 | 最近一批有信号的题数 |",
        "|---|---|---|---|---:|---:|---:|",
    ]
    for j in q["jobs"]:
        seed, arm = j["seed"], j["arm"]
        h, side = arm.split("_")
        root = RUN / str(seed) / arm
        label = status[j["status"]]
        step = j.get("step", FIRST - 1)
        count = read(root / f"step-{step}.json")["groups"] if step >= FIRST else "—"
        if j["status"] != "queued":
            name = (
                "result.json"
                if j["status"] == "complete"
                else "score.log"
                if (root / "score.log").exists()
                else "train.log"
            )
            label = f"[{label}]({seed}/{arm}/{name})"
        lines.append(
            f"| {seed} | {NAMES[h]} | {side} | {label} | {j.get('gpu', '—')} | {step - FIRST + 1}/{total} | {count} |"
        )
    for pair in PAIRS:
        for seed in SEEDS:
            if (seed, pair) not in partial and all(
                (seed, f"{h}_{s}") in completed for h in pair for s in "AB"
            ):
                partial[seed, pair] = contrast(seed, pair)
    if partial:
        lines += [
            "",
            "已完成配对的保护差，单位为百分点。正值表示四测历史错答对给分测试的适应较少。需结合截断和正确率解释。",
            "",
            "| 种子 | 比较 | 10 批 | 40 批 | 80 批 |",
            "|---|---|---:|---:|---:|",
            *partial.values(),
        ]
    if (RUN / "RESULTS_zh.md").exists():
        lines += ["", "[最终配对结果与按题重抽区间](RESULTS_zh.md)"]
    tmp = RUN / f".progress-{os.getpid()}"
    tmp.write_text("\n".join(lines) + "\n")
    tmp.replace(RUN / "PROGRESS_zh.md")


if __name__ == "__main__":
    partial = {}
    while True:
        path = RUN / "queue.json"
        queue = read(path)
        if len(sys.argv) > 1 and queue["pid"] != int(sys.argv[1]):
            break
        render(queue, partial)
        if (RUN / "RESULTS_zh.md").exists() or time.time() - path.stat().st_mtime > 180:
            break
        time.sleep(20)
