"""No training imports requiring CUDA. Score only after training and dev generation finish."""

import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np

from decide import decide
from online import service, strip, validate
from study import (
    ARMS,
    BATCH,
    DRAWS,
    EVAL_DRAWS,
    FIRST,
    LAST,
    PLAN,
    RUN,
    SEEDS,
    file,
    read,
    sha,
    verify,
    write,
)


def check_batch(data, record):
    rows, d = data["rows"], data["decision"]
    trace = iter(d["trail"])

    def query(i, j):
        ri, test, ok = next(trace)
        assert (i, j + 1) == (ri, test)
        return ok

    replay = decide(data["arm"], data["seed"], data["step"], query, d["target"])
    assert next(trace, None) is None
    assert replay.pop("adv") == [r["adv"] for r in rows]
    assert all(v == d[k] for k, v in replay.items())
    assert all(
        (s == "1") == ok and (s == "I") == (not rows[i]["valid"])
        for s, (i, j, ok) in zip(d["status"], d["trail"], strict=True)
    )
    assert d["calls"] == record["calls"] <= 128 and d["groups"] == record["groups"]
    assert sum(r["adv"] > 0 for r in rows) == record["positive"]
    assert sum(r["adv"] != 0 for r in rows) == record["update"]["active"]
    assert all(data[k] == record[k] for k in ("arm", "seed", "step", "plan"))


def masks(path, judge, rows, n):
    items = strip(rows)
    if path.exists():
        result = read(path)
    else:
        result = judge(items)
        write(path, result)
    assert len(result) == len(items) and all(
        len(m) == n and set(m) <= set("01ETI") for m in result
    )
    return result


def train_summary(root, seed, arm, meta):
    pool = file("train-prompts.json")
    order = file(f"order-{seed}.json")
    totals = Counter()
    coverage = set()
    started = time.monotonic()
    with service("audit") as judge:
        for step in range(FIRST, LAST + 1):
            info = read(root / f"step-{step}.json")
            path = root / f"batch-{step}.json"
            assert sha(path) == info["batch_sha"]
            assert (info["seed"], info["arm"], info["step"], info["plan"]) == (
                seed,
                arm,
                step,
                meta["plan"],
            )
            data = read(path)
            check_batch(data, info)
            assert meta["counts"][step - FIRST] == info["groups"]
            rows = data["rows"]
            qs = [pool[k] for k in order[(step - 1) * 32 : step * 32]]
            validate(rows, qs, DRAWS, seed * 1000000 + 128 * step)
            pos = [r for r in rows if r["adv"] > 0]
            coverage.update(r["id"] for r in pos)
            scores = masks(root / f"audit-{step}.json", judge, pos, 2)
            assert all("I" not in m for m in scores)
            totals.update(
                {
                    k: info[k]
                    for k in (
                        "calls",
                        "groups",
                        "positive",
                        "truncated",
                        "invalid",
                        "tokens",
                        "seconds",
                    )
                }
            )
            totals.update(
                generated=len(rows),
                wrong=sum("0" in m for m in scores),
                audit_failed=sum(m != "11" for m in scores),
                audit_runtime_or_timeout=sum("E" in m or "T" in m for m in scores),
                queries_audit=2 * len(scores),
                active=info["update"]["active"],
                updates=int(info["update"]["updated"]),
                norm_sum=info["update"]["norm"],
                sample_seconds=data["sample_seconds"],
                judge_seconds=data["judge_seconds"],
            )
            if step % 25 == 0:
                print("AUDITED", step, flush=True)
    assert (
        totals["generated"] == (LAST - FIRST + 1) * BATCH * DRAWS
        and totals["positive"] > 0
    )
    return dict(
        **totals,
        covered=len(coverage),
        unmatched=meta["deficit"],
        pairs=None if arm == "rotate" else totals["groups"],
        wrong_per_generation=totals["wrong"] / totals["generated"],
        wrong_per_positive=totals["wrong"] / totals["positive"],
        seconds_audit=time.monotonic() - started,
    )


def dev_summary(root, seed):
    pool = list(file("eval-prompts.json").values())
    started = time.monotonic()
    by_question = {}
    totals = Counter()
    with service("dev") as judge:
        for i in range(0, len(pool), 8):
            qs = pool[i : i + 8]
            rows = read(root / f"dev-{i}.json")
            validate(rows, qs, EVAL_DRAWS, seed * 1000000 + 500000 + i * EVAL_DRAWS)
            scores = masks(root / f"strict-{i}.json", judge, rows, 10)
            totals.update(
                generated=len(rows),
                strict=sum(m == "1" * 10 for m in scores),
                invalid=sum("I" in m for m in scores),
                truncated=sum(not r["stopped"] for r in rows),
            )
            for g, q in enumerate(qs):
                chunk = scores[g * EVAL_DRAWS : (g + 1) * EVAL_DRAWS]
                by_question[q["id"]] = chunk.count("1" * 10) / EVAL_DRAWS
    assert len(by_question) == 93 and totals["generated"] == 1488
    return dict(
        **totals,
        pass1=totals["strict"] / totals["generated"],
        by_question=by_question,
        seconds_score=time.monotonic() - started,
    )


def score(seed, arm):
    assert seed in SEEDS and arm in ARMS
    root = RUN / str(seed) / arm
    meta = read(root / "trained.json")
    assert sha(PLAN) == meta["plan"] == read(root / "generated.json")["plan"]
    dev = dev_summary(root, seed)
    train = train_summary(root, seed, arm, meta)
    result = dict(
        seed=seed,
        arm=arm,
        plan=meta["plan"],
        train=train,
        dev=dev,
        analysis_sha=sha(Path(__file__)),
    )
    write(root / "result.json", result)
    print("RESULT", seed, arm, dev["pass1"], train["wrong_per_generation"])


def paired(delta):
    assert delta.shape == (2, 93)
    idx = np.random.default_rng(20261230).integers(0, 93, size=(5000, 93))

    def interval(vals):
        return [
            float(vals.mean()),
            *np.percentile(vals[idx].mean(axis=1), [2.5, 97.5]).tolist(),
        ]

    return {
        "mean": interval(delta.mean(axis=0)),
        **{str(s): interval(v) for s, v in zip(SEEDS, delta, strict=True)},
    }


def report():
    # Every delta is confirm4 minus its named reference. Common question indices across seeds.
    plan = sha(PLAN)
    ids = list(file("eval-prompts.json"))
    results = {
        (s, a): read(RUN / str(s) / a / "result.json") for s in SEEDS for a in ARMS
    }
    assert all(
        r["plan"] == plan and r["analysis_sha"] == sha(Path(__file__))
        for r in results.values()
    )

    def values(arm):
        return np.array(
            [[results[s, arm]["dev"]["by_question"][i] for i in ids] for s in SEEDS]
        )

    diff = {a: paired(values("confirm4") - values(a)) for a in ARMS[1:]}
    write(RUN / "paired.json", dict(plan=plan, difference=diff))
    lines = [
        "# 动态四测复核的在线开发集结果",
        "",
        "每题独立生成 16 次，用十测全过次数除以 16 估计单次成功率。93 题等权。两个训练种子等权。区间按题配对重抽 5,000 次，仅反映题目间波动。",
        "",
        "| 四测复核减去对照 | 种子 42 | 种子 137 | 平均差和 95% 区间（百分点） |",
        "|---|---:|---:|---:|",
    ]
    for a, x in diff.items():
        mu, lo, hi = np.array(x["mean"]) * 100
        lines.append(
            f"| {a} | {x['42'][0] * 100:+.2f} | {x['137'][0] * 100:+.2f} | {mu:+.2f} [{lo:+.2f}, {hi:+.2f}] |"
        )
    lines += [
        "",
        "错误强化指正权重程序在第 9 或 10 条测试上至少有一次明确输出错误。无效包含截断。训练耗时为各步生成、判题、记录批次和参数更新用时之和。",
        "",
        "| 种子 | 分支 | 新题全过率 | 新题截断 / 无效 | 错误强化 / 全部 | 错误强化 / 正权重 | 正权重数 | 配对数 | 更新步数 | 训练截断 / 无效 | 训练查询 | 训练小时 |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for (s, a), r in results.items():
        d, t = r["dev"], r["train"]
        pairs = t["pairs"] if a != "rotate" else "全组"
        lines.append(
            f"| {s} | {a} | {d['pass1']:.2%} | {d['truncated']} / {d['invalid']} | {t['wrong_per_generation']:.2%} | {t['wrong_per_positive']:.2%} | {t['positive']} | {pairs} | {t['updates']} | {t['truncated']} / {t['invalid']} | {t['calls']} | {t['seconds'] / 3600:.2f} |"
        )
    lines += [
        "",
        f"每分支每种子生成训练回答 {(LAST - FIRST + 1) * BATCH * DRAWS:,} 份，开发回答 1,488 份。单测 GRPO 使用组内所有回答，配对数不适用。",
    ]
    for s in SEEDS:
        gap = results[s, "matched"]["train"]["unmatched"]
        if gap:
            lines.append(f"种子 {s} 配对对照尚缺 {gap} 对，不能按完全等量解释。")
    lines += [
        "",
        "开发集只用于筛查。继续试验前还要检查两个种子的主差值、错误强化、截断与少更新的影响。",
    ]
    (RUN / "RESULTS_zh.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    verify()
    if len(sys.argv) == 1:
        report()
    else:
        score(int(sys.argv[1]), sys.argv[2])
