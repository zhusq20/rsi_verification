"""Replay decisions and audit positives after the frozen dev generation finishes."""

import sys
from pathlib import Path
import numpy as np
from experiments.hidden_confirm.analyze import (
    check_batch as check_batch,
    dev_summary,
    train_summary,
    paired,
)
from study import (
    ARMS,
    REFERENCES,
    PLAN,
    RUN,
    SEEDS,
    LAST,
    file,
    read,
    ref,
    sha,
    verify,
    write,
)


def score(seed, arm):
    assert seed in SEEDS and arm in ARMS
    root = RUN / str(seed) / arm
    meta = read(root / "trained.json")
    assert sha(PLAN) == meta["plan"] == read(root / "generated.json")["plan"]
    d = dev_summary(root, seed)
    write(root / "dev_result.json", dict(plan=meta["plan"], dev=d))
    t = train_summary(root, seed, arm, meta)
    if arm == "group8":
        t["pairs"] = None
    t["active_tokens"] = sum(
        read(root / f"step-{i}.json")["active_tokens"] for i in range(1, LAST + 1)
    )
    write(
        root / "result.json",
        dict(
            seed=seed,
            arm=arm,
            plan=meta["plan"],
            dev=d,
            train=t,
            analysis_sha=sha(Path(__file__)),
        ),
    )
    print("RESULT", seed, arm, d["pass1"], t["wrong_per_generation"])


def collect():
    refs = verify()["reference_sha"]
    out = {}
    for s in SEEDS:
        for a in ARMS + REFERENCES:
            if a in ARMS:
                record = read(RUN / str(s) / a / "result.json")
                assert record["plan"] == sha(PLAN) and record["analysis_sha"] == sha(
                    Path(__file__)
                )
            else:
                path = ref(s, a) / "result.json"
                assert sha(path) == refs[f"{s}/{a}"]
                record = read(path)
            d = record["dev"]
            assert (s, a) == (record["seed"], record["arm"])
            assert (
                d["generated"] == 1488
                and d["strict"] / 1488
                == d["pass1"]
                == sum(d["by_question"].values()) / 93
            )
            out[s, a] = record
    return out


def comparisons(results, ids):
    def values(a):
        return np.array(
            [[results[s, a]["dev"]["by_question"][i] for i in ids] for s in SEEDS]
        )

    return {
        f"{a} - {b}": paired(values(a) - values(b))
        for a, b in [
            ("group8", "rotate"),
            ("pair8", "rotate"),
            ("group8", "pair8"),
            ("group8", "confirm4"),
            ("pair8", "confirm4"),
            ("group8", "sequential2"),
            ("pair8", "sequential2"),
        ]
    }


def report():
    results = collect()
    diff = comparisons(results, list(file("eval-prompts.json")))
    write(RUN / "paired.json", dict(plan=sha(PLAN), difference=diff))
    lines = [
        "# Group8 与 Pair8 在线实验结果",
        "",
        "93 道开发题各独立采样 16 次，十测全过计成功，截断、无效都计失败。按题和种子等权。主比较为 Group8 减轮换单测 GRPO。95% 区间按题配对重抽 5,000 次，未计入重训波动。开发题曾用于离线选样研究。",
        "",
        "| Pass@1 | 种子 42 | 种子 137 | 平均 |",
        "|---|---:|---:|---:|",
    ]
    for a in ARMS + REFERENCES:
        u, v = [results[s, a]["dev"]["pass1"] for s in SEEDS]
        lines.append(f"| {a} | {u:.2%} | {v:.2%} | {(u + v) / 2:.2%} |")
    lines += [
        "",
        "| 差值（百分点） | 种子 42 | 种子 137 | 平均和 95% 区间 |",
        "|---|---:|---:|---:|",
    ]
    for key, x in diff.items():
        mu, lo, hi = 100 * np.array(x["mean"])
        lines.append(
            f"| {key} | {100 * x['42'][0]:+.2f} | {100 * x['137'][0]:+.2f} | {mu:+.2f} [{lo:+.2f}, {hi:+.2f}] |"
        )
    lines += [
        "",
        "| 种子 | 方法 | 开发截断率 | 误奖 / 全部 | 误奖 / 正例 | 正例 | 覆盖题 | 更新步 | 训练查询 | 训练小时 |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for (s, a), r in results.items():
        d, t = r["dev"], r["train"]
        lines.append(
            f"| {s} | {a} | {d['truncated'] / 1488:.2%} | {t['wrong_per_generation']:.2%} | {t['wrong_per_positive']:.2%} | {t['positive']} | {t['covered']} | {t['updates']} | {t['calls']} | {t['seconds'] / 3600:.2f} |"
        )
    lines += [
        "",
        "误奖指正权重回答在第九或十测上至少一次明确输出错误。两组只在相同回答上保证查询完全相同。首批复用同种子初始模型的生成，首次判题时间另计。基线按原实验记录。",
    ]
    tmp = RUN / "results.tmp"
    tmp.write_text("\n".join(lines) + "\n")
    tmp.replace(RUN / "RESULTS_zh.md")


if __name__ == "__main__":
    verify()
    if len(sys.argv) == 1:
        report()
    else:
        score(int(sys.argv[1]), sys.argv[2])
