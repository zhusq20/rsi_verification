"""Summarize paired MATH-500 evaluations without selecting a checkpoint."""

import argparse
import csv
from datetime import datetime, timezone
import io
from functools import lru_cache
import fcntl
from pathlib import Path
import time

from fixed_design import (
    ARMS,
    SEEDS,
    STEPS,
    EVAL,
    EVAL_LIMIT,
    design,
    evaluation_source,
    inline_limit,
    read,
    write,
)


def saved_step(arm):
    lo, hi = 0, STEPS + 1
    while hi > lo + 1:
        mid = (lo + hi) // 2
        if (arm / f"ckpt-{mid}/update.json").is_file():
            lo = mid
        else:
            hi = mid
    return lo


@lru_cache(maxsize=400)
def assessment(path, step, question_ids):
    # Published evaluation files are atomic and immutable.
    rows = read(path)
    if tuple(r["id"] for r in rows) != question_ids or any(
        r["version"] != step for r in rows
    ):
        raise ValueError(f"Misaligned evaluation: {path}")
    return dict(
        correct=sum(r["correct"] for r in rows),
        truncated=sum(r.get("status") == "length" for r in rows),
        no_box=sum(r.get("status") == "stop" and not r["final"] for r in rows),
    )


def summarize(root, complete=False, *, archived=False):
    (seed,) = SEEDS
    run = root / f"seed-{seed}"
    observed = {}
    step_count = 0
    source = run if archived else evaluation_source(run)
    limit = EVAL_LIMIT
    if (run / "design.json").is_file():
        cfg = design(run)
        if (
            cfg["seed"] != seed
            or cfg["dataset"]["repo"] != "PRIME-RL/Eurus-2-RL-Data"
            or cfg["steps"] != STEPS
            or cfg["eval_steps"] != list(EVAL)
        ):
            raise ValueError(f"Study design mismatch: {run}")
        ids = tuple(r["id"] for r in read(run / "eval.jsonl"))
        if len(set(ids)) != 500 or len(ids) != 500:
            raise ValueError("Expected 500 different evaluation questions")
        step_count = min(saved_step(run / arm) for arm in ARMS)
        if source == run:
            limit = cfg.get("eval_limit", EVAL_LIMIT)
        scheduled = [
            t for t in EVAL if not archived or inline_limit(run, t, cfg) == limit
        ]
        for step in scheduled:
            if step > step_count:
                break
            paths = {
                arm: source / (arm if step else "baseline") / f"eval-{step}.jsonl"
                for arm in ARMS
            }
            if not all(path.is_file() for path in paths.values()):
                continue
            observed[step] = {
                arm: assessment(path, step, ids) for arm, path in paths.items()
            }
    if complete and (
        not (run / "analysis/checks.json").exists() or set(observed) != set(EVAL)
    ):
        raise ValueError("Missing audit or paired evaluations")
    suffix = f"-{limit}" if archived else ""
    rows = []
    table = io.StringIO()
    writer = csv.writer(table)
    writer.writerow(
        [
            "step",
            "arm",
            "seed",
            "correct",
            "accuracy_pct",
            "paired_delta_pp",
            "truncated",
            "no_box",
            "max_tokens",
        ]
    )
    for step, group in observed.items():
        base = group["baseline"]["correct"]
        values = []
        for arm, record in group.items():
            n = record["correct"]
            values.append(f"{n / 5:.1f}%")
            writer.writerow(
                [
                    step,
                    arm,
                    seed,
                    n,
                    n / 5,
                    (n - base) / 5,
                    record["truncated"],
                    record["no_box"],
                    limit,
                ]
            )
        rows.append(f"| {step} | " + " | ".join(values) + " |")
    status = (root / "state").read_text().strip() if (root / "state").exists() else ""
    if complete or status == "exit 0":
        title = "训练与核验完成"
    elif status.startswith("exit "):
        title = "运行中断，详见启动日志"
    else:
        title = "训练进度"
    if archived:
        title = "训练进程的原始评测归档"
    due = [
        str(t) for t in EVAL if t <= step_count and t not in observed and not archived
    ]
    pending = "等待五组全部核验的步数为 " + "、".join(due) + "。" if due else ""
    page = [
        f"# Eurus-2-RL 五组实验 · {title} · MATH-500 上限 {limit:,}",
        "",
        "记录时间为 "
        + datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
        + "。",
        "",
        f"只运行种子 {seed}。五组均已保存到第 **{step_count}/{STEPS}** 步。",
        "",
        "下表是五组在相同 500 道 MATH-500 留出题上的准确率。模型读完指令和题目后，每次取概率最高的下一个文字片段，每题答一次。一个 token 是模型一次处理的文字片段，可短至一个数字或一个词的一部分。"
        f"最多生成 {limit:,} 个 token，不含输入，计入生成的停止符。截断和缺答均计错。第 0 步共用同一份作答。FP 表示额外放过错答，FN 表示额外拒绝正答。{pending}",
        "",
        "| 评测步 | 原判 | FP 5% | FP 10% | FN 5% | FN 10% |",
        "|---:|---:|---:|---:|---:|---:|",
        *rows,
        "",
        f"主要比较第 500 步。[历次评测](paired{suffix}.csv)记录答对题数、准确率、相对同一步原判组的差值（百分点）、截断数和正常结束却没有最终答案的题数。",
        "",
        "[启动日志](study.log) · [逐步判分](seed-42/logs/judging.log) · [训练配置](seed-42/design.json)",
        "",
    ]
    if source != run:
        page.extend(
            [
                "[4,096 评测配置](math500-4096/plan.json) · [核验进度](math500-4096/status.json) · [原始短评测归档](progress-1536.md)",
                "",
            ]
        )
    for name, data in [
        (f"paired{suffix}.csv", table.getvalue()),
        (f"progress{suffix}.md", "\n".join(page)),
    ]:
        write(root / name, data)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--complete", action="store_true")
    mode.add_argument("--watch", action="store_true")
    args = parser.parse_args()
    while True:
        with (args.root / "summary.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            run = args.root / f"seed-{SEEDS[0]}"
            if evaluation_source(run) != run:
                summarize(args.root, archived=True)
            summarize(args.root, args.complete)
        if not args.watch or (args.root / "state").read_text().strip() != "running":
            break
        time.sleep(60)
