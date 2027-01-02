"""Descriptive paired intervals for the static dev answers, separate from the challenge."""

import numpy as np
from study import SEEDS, PAIRS, HISTORIES, RUN, PLAN, sha, write, file, verify


def summarize():
    verify()
    raw = file("baseline.json")
    ids = list(file("eval-prompts.json"))
    n = len(ids)
    assert n == 93
    draws = np.random.default_rng(20261231).integers(n, size=(5000, n))
    ix = np.vstack([np.arange(n), draws])
    means = {}
    for h in HISTORIES:
        rows = [raw[f"{seed}/{h}"]["by_question"] for seed in SEEDS]

        def rate(key):
            x = np.array([[r[q][key] for q in ids] for r in rows])
            return x[:, ix].mean(axis=2)

        wrong, cut = rate("weak_wrong"), rate("cut")
        means[h] = dict(
            wrong=wrong,
            completed_wrong=wrong / (1 - cut),
            cut=cut,
            strict=rate("strict"),
        )

    results = {}
    lines = [
        "# 实验 A · 续训前的开发集差异",
        "",
        "使用 8 个检查点已有的 11,904 份程序。每道题从前八测等概率选一条，程序通过该测且在末两测至少一次明确输出错误，计作弱测误放。十测全过与误放均按所有程序计算。未截断中误放只在每个种子内改用所有未截断回答作分母。",
        "",
        "差值均为单测历史减四测历史，单位为百分点。两种子等权，按 93 道题配对重抽 5,000 次，所有历史和种子共用抽样下标。每次重算分子和分母。区间只反映题间波动。",
        "",
        "| 比较 | 指标 | 单测历史 | 四测历史 | 差值 | 95% 区间 |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for weak, strong in PAIRS:
        label = f"{weak} − {strong}"
        results[label] = {}
        for key, title in (
            ("wrong", "弱测误放"),
            ("completed_wrong", "未截断中误放"),
            ("cut", "截断"),
            ("strict", "十测全过"),
        ):
            a, b = (means[h][key].mean(axis=0) for h in (weak, strong))
            gap = (a - b) * 100
            lo, hi = np.percentile(gap[1:], [2.5, 97.5])
            results[label][key] = dict(
                weak=a[0], strong=b[0], diff_pp=gap[0], ci_pp=[lo, hi]
            )
            lines.append(
                f"| {label} | {title} | {a[0]:.2%} | {b[0]:.2%} | {gap[0]:+.2f} | [{lo:+.2f}, {hi:+.2f}] |"
            )
    lines += [
        "",
        "未截断集合随模型变化，条件比较仅用于诊断，无法据此估计截断的因果贡献。两组历史在开发题上的起点差异，不能替代换回弱验证后的适应量。",
        "",
        "[分种子读数](BASELINE_zh.md) · [续训进度](PROGRESS_zh.md)",
    ]
    write(RUN / "baseline_pairs.json", dict(plan=sha(PLAN), results=results))
    text = "\n".join(lines) + "\n"
    (RUN / "BASELINE_PAIRS_zh.md").write_text(text)
    print(text)


if __name__ == "__main__":
    summarize()
