"""Reuse paired question bootstrap, independent audits and trace checks."""

import sys
from collections import Counter
from pathlib import Path
import numpy as np
from experiments.hidden_confirm import analyze as base
from experiments.hidden_confirm.analyze import train_summary, dev_summary, paired
from decide import decide
from study import MAX_CHECKS
from study import ARMS, SEEDS, FIRST, LAST, PLAN, RUN, file, read, write, verify, sha


def check_batch(data, record):
    rows, d = data["rows"], data["decision"]
    trace = iter(d["trail"])

    def query(i, j):
        ri, t, ok = next(trace)
        assert (i, j + 1) == (ri, t)
        return ok

    replay = decide(data["arm"], data["seed"], data["step"], query, d["target"])
    assert next(trace, None) is None
    assert replay.pop("adv") == [r["adv"] for r in rows]
    assert all(d[k] == v for k, v in replay.items())
    assert all(
        (s == "1") == ok and (s == "I") == (not rows[i]["valid"])
        for s, (i, j, ok) in zip(d["status"], d["trail"], strict=True)
    )
    assert d["calls"] == record["calls"] == MAX_CHECKS
    assert d["groups"] == record["groups"] == record["positive"]
    assert 2 * d["groups"] == record["update"]["active"]
    assert all(data[k] == record[k] for k in ("arm", "seed", "step", "plan"))


def score(seed, arm):
    base.check_batch = check_batch
    assert seed in SEEDS and arm in ARMS
    root = RUN / str(seed) / arm
    meta = read(root / "trained.json")
    assert sha(PLAN) == meta["plan"] == read(root / "generated.json")["plan"]
    dev = dev_summary(root, seed)
    train = train_summary(root, seed, arm, meta)
    totals, shadow = Counter(), Counter()
    distinct = set()
    for step in range(FIRST, LAST + 1):
        b = read(root / f"batch-{step}.json")
        d = b["decision"]
        shadow.update(d["shadow"])
        totals.update(
            d_calls=d["d_calls"],
            extra_groups=len(d["recovered"]),
            selected_extra=d["chosen_recovered"],
            clipped=int(read(root / f"step-{step}.json")["update"]["norm"] > 1.0),
        )
        for g in d["recovered"]:
            if any(r["adv"] > 0 for r in b["rows"][4 * g : 4 * g + 4]):
                distinct.add(b["rows"][4 * g]["id"])
    assert train["groups"] == shadow[arm] and shadow["L"] == shadow["D"]
    train.update(**totals, shadow=dict(shadow), distinct_extra=len(distinct))
    write(
        root / "result.json",
        dict(
            seed=seed,
            arm=arm,
            plan=sha(PLAN),
            dev=dev,
            train=train,
            analysis_sha=sha(Path(__file__)),
        ),
    )
    print("result", seed, arm, dev["pass1"], train["groups"], train["selected_extra"])


def report():
    ids = list(file("eval-prompts.json"))
    data = {(s, a): read(RUN / str(s) / a / "result.json") for s in SEEDS for a in ARMS}
    assert all(
        r["plan"] == sha(PLAN) and r["analysis_sha"] == sha(Path(__file__))
        for r in data.values()
    )

    def y(a):
        return np.array(
            [[data[s, a]["dev"]["by_question"][i] for i in ids] for s in SEEDS]
        )

    diff = {a: paired(y("H") - y(a)) for a in ("L", "U")}
    write(RUN / "paired.json", dict(plan=sha(PLAN), difference=diff))
    lines = [
        "# 续训 160 批的开发集结果",
        "",
        "93 题，每题 16 答，截断和无效均计失败。两个种子等权，按题配对重抽 5,000 次，区间不含重训波动。",
        "",
        "| Pass@1 差值（百分点） | 42 | 137 | 平均及 95% 区间 |",
        "|---|---:|---:|---:|",
    ]
    for a, x in diff.items():
        mu, lo, hi = np.array(x["mean"]) * 100
        lines.append(
            f"| H − {a} | {100 * x['42'][0]:+.2f} | {100 * x['137'][0]:+.2f} | {mu:+.2f} [{lo:+.2f}, {hi:+.2f}] |"
        )
    lines += [
        "",
        "| 种子 | 组 | Pass@1 | 配对 | 其中首测全过 | 覆盖题 | 更新步 | 错误 / 正例 | 错误 / 全部 | 训练截断 | 开发截断 | 查询 |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for (s, a), r in data.items():
        t, d = r["train"], r["dev"]
        lines.append(
            f"| {s} | {a} | {d['pass1']:.2%} | {t['groups']} | {t['selected_extra']} | {t['covered']} | {t['updates']} | {t['wrong_per_positive']:.2%} | {t['wrong_per_generation']:.2%} | {t['truncated'] / t['generated']:.2%} | {d['truncated'] / d['generated']:.2%} | {t['calls']} |"
        )
    lines += [
        "",
        "H−L 检验随机减量，H−U 检验首测全过组的贡献。L 的数量在自己的回答上匹配旧动态规则。训练轨迹会分化。本轮没有单测参照，不能据此确认奖励质量的净收益或等效。",
    ]
    (RUN / "RESULTS_zh.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    verify()
    if len(sys.argv) == 1:
        report()
    else:
        score(int(sys.argv[1]), sys.argv[2])
