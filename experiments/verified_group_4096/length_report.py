"""Pair new draws across output caps, retaining the historical draws as a separate comparison."""

import csv
from collections import Counter
from pathlib import Path

import numpy as np
from fresh import (
    CHUNKS,
    JOBS,
    OFFSET,
    OUT,
    check,
    file,
    folder,
    manifest,
    original,
    read,
    sha,
    write,
)

ARMS = ("rotate", "group8", "pair8")
LABELS = dict(rotate="GRPO", group8="Group8", pair8="Pair8")
SEEDS = (42, 137)
WIN = "1" * 10
CAP = 2048


def classify(row, mask):
    n = len(row["tokens"])
    assert len(mask) == 10 and set(mask) <= set("10IET")
    assert row["stopped"] or mask == "I" * 10
    hit = int(mask == WIN)
    ended_late = n > CAP and row["stopped"]
    return Counter(
        draws=1,
        pass4=hit,
        pass2=hit * int(n <= CAP),
        late=hit * int(n > CAP),
        cut2=int(n > CAP),
        cut4=int(not row["stopped"]),
        cost4=n,
        cost2=min(CAP, n),
        invalid=int("I" in mask),
        timeout=int("T" in mask),
        late_invalid=int(ended_late and "I" in mask),
        late_wrong=int(ended_late and "0" in mask),
        late_runtime=int(ended_late and "0" not in mask and "E" in mask),
        late_timeout=int(
            ended_late and not set(mask).intersection("0E") and "T" in mask
        ),
    )


def audit(job, qs):
    seed, arm = job
    root, old = folder(*job), original(*job)
    assert read(root / "generated.json") == dict(
        plan=sha(OUT / "plan.json"), seed=seed, arm=arm
    )
    ref = read(old / "result.json")
    assert (ref["seed"], ref["arm"]) == job
    byq = {q["id"]: Counter() for q in qs}
    subset = []
    for i in CHUNKS:
        f = root / f"dev-{i}.json"
        rows = check(job, i, read(f), qs[i : i + 8])
        scores = read(root / f"strict-{i}.json")
        assert scores["batch_sha"] == sha(f)
        prev = read(old / f"dev-{i}.json")
        labels = read(old / f"strict-{i}.json")
        for r, m, b, h in zip(rows, scores["masks"], prev, labels, strict=True):
            assert (r["id"], r["slot"]) == (b["id"], b["slot"])
            assert r["seed"] - b["seed"] == OFFSET - 500000
            x = classify(r, m)
            x.update(
                historical_cut=int(not b["stopped"]), historical_pass=int(h == WIN)
            )
            if not b["stopped"]:
                assert len(b["tokens"]) == CAP and h == "I" * 10
                x.update(
                    old_cut_pass2=x["pass2"],
                    old_cut_pass4=x["pass4"],
                    old_cut_stopped=int(r["stopped"]),
                )
                subset.append(
                    dict(
                        seed=seed,
                        arm=arm,
                        question=r["id"],
                        slot=r["slot"],
                        old_rng=b["seed"],
                        fresh_rng=r["seed"],
                        tokens=len(r["tokens"]),
                        stopped=r["stopped"],
                        pass2=x["pass2"],
                        pass4=x["pass4"],
                        mask=m,
                    )
                )
            byq[r["id"]].update(x)
    assert all(
        v["draws"] == 16 and v["historical_pass"] / 16 == ref["dev"]["by_question"][k]
        for k, v in byq.items()
    )
    total = Counter()
    for v in byq.values():
        total.update(v)
    assert total["draws"] == 1488 and total["historical_cut"] == ref["dev"]["truncated"]
    assert total["historical_pass"] == ref["dev"]["strict"]
    assert total["pass2"] + total["late"] == total["pass4"]
    assert total["cut2"] - total["cut4"] == sum(
        total[k]
        for k in ("late", "late_invalid", "late_wrong", "late_runtime", "late_timeout")
    )
    return total, byq, subset


def deltas(byq):
    ids = list(byq[42, "rotate"])
    indices = np.random.default_rng(20261230).integers(0, 93, size=(5000, 93))

    def values(arm, k):
        return np.array([[byq[s, arm][q][k] / 16 for q in ids] for s in SEEDS])

    def interval(y):
        return [
            float(y.mean()),
            *np.percentile(y[indices].mean(axis=1), [2.5, 97.5]).tolist(),
        ]

    out = {}
    for a, b in [("group8", "rotate"), ("pair8", "rotate"), ("group8", "pair8")]:
        for k in ("historical_pass", "pass2", "pass4", "late"):
            d = values(a, k) - values(b, k)
            out[f"{a}-{b}/{k}"] = {
                **{str(s): interval(y) for s, y in zip(SEEDS, d, strict=True)},
                "pooled": interval(d.mean(axis=0)),
            }
    return out


def save_csv(name, rows):
    target = OUT / name
    with target.with_suffix(".tmp").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    target.with_suffix(".tmp").replace(target)


def collect():
    assert manifest() == read(OUT / "plan.json")
    qs = list(file("eval-prompts.json").values())
    totals, byq, subset, rows = {}, {}, [], []
    for j in JOBS:
        v, q, cut = audit(j, qs)
        totals[j] = v
        byq[j] = q
        subset.extend(cut)
        for k, x in q.items():
            rows.append(dict(seed=j[0], arm=j[1], question=k, **{f: x[f] for f in v}))
    assert len(subset) == 946 and len(rows) == 558
    save_csv("questions.csv", rows)
    save_csv("old_truncated_slots.csv", subset)
    diff = deltas(byq)
    write(
        OUT / "summary.json",
        dict(
            plan=sha(OUT / "plan.json"),
            analysis=sha(Path(__file__)),
            branches={f"{s}/{a}": v for (s, a), v in totals.items()},
            paired=diff,
        ),
    )
    return totals, diff


def report():
    data, diff = collect()
    merged = {a: data[42, a].copy() for a in ARMS}
    for a in ARMS:
        merged[a].update(data[137, a])
    ended = sum(x["cut2"] - x["cut4"] for x in merged.values())
    extra = sum(x["cost4"] - x["cost2"] for x in merged.values())
    late = sum(x["late"] for x in merged.values())
    old_ok = sum(x["old_cut_pass4"] for x in merged.values())
    old_short = sum(x["old_cut_pass2"] for x in merged.values())
    lines = [
        "# 从题目重新生成，延长上限能多得到多少份正确回答？",
        "",
        "使用第 800 批的六份固定权重，重新读取 93 道开发题。每题每个模型抽 16 份程序，每次按温度 0.75 采样下一个 token（模型一次处理的文字片段），遇到停止标记或用完 4,096 个输出 token 即停止。长度不含题目，包含实际生成的停止标记。三种方法共享新的抽样编号，生成时未提供旧回答。每份程序须通过全部十项测试，截断或无效均计失败。",
        "",
        f"8,928 份回答共多生成 {extra:,} 个输出 token，新增 {ended} 份正常停止的回答，其中 {late} 份十测全过。历史截断的 946 个位置本次有 {old_ok} 份成功，其中 {old_short} 份在 2,048 以内就已完成。",
        "",
        "## 分离抽样波动和延长上限的贡献",
        "",
        "在新生成的同一批回答中，2,048 以内正常结束且十测全过的计入两列。更晚才结束且全过的仅计入 4,096 列。这样可以固定抽样比较两个上限。历史列采用上次的抽样，单独展示。每个训练种子有 1,488 份回答，合并后各 2,976 份。",
        "",
        "| 训练种子 | 方法 | 历史 2,048 | 本次按 2,048 计 | 本次 4,096 | 延长后新增通过 | 增幅（百分点） |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for s in [*SEEDS, "合并"]:
        for a in ARMS:
            v = merged[a] if s == "合并" else data[s, a]
            n = v["draws"]
            lines.append(
                f"| {s} | {LABELS[a]} | {v['historical_pass'] / n:.2%} | {v['pass2'] / n:.2%} | {v['pass4'] / n:.2%} | {v['late']} | {100 * v['late'] / n:+.3f} |"
            )
    lines.extend(
        [
            "",
            "## 相同题目上的差值",
            "",
            "单位为百分点。差值根据未舍入数值计算。按题配对重抽 5,000 次，两种子共用抽到的题目并等权平均。95% 区间只反映题目抽样波动。最后一列衡量生成上限提高后，前者相对后者的优势增加了多少。",
            "",
            "| 比较 | 历史差值 | 同批 2,048 差值 | 4,096 差值和 95% 区间 | 优势变化和 95% 区间 |",
            "|---|---:|---:|---:|---:|",
        ]
    )

    def fmt(v):
        x, lo, hi = 100 * np.array(v)
        if lo == hi == 0:
            return "0.000（样本中无变动）"
        return f"{x:+.3f} [{lo:+.3f}, {hi:+.3f}]"

    for a, b in [("group8", "rotate"), ("pair8", "rotate"), ("group8", "pair8")]:
        hist, short, long, change = [
            diff[f"{a}-{b}/{k}"]["pooled"]
            for k in ("historical_pass", "pass2", "pass4", "late")
        ]
        assert abs((long[0] - short[0]) - change[0]) < 1e-12
        lines.append(
            f"| {LABELS[a]} − {LABELS[b]} | {hist[0] * 100:+.3f} | {short[0] * 100:+.3f} | {fmt(long)} | {fmt(change)} |"
        )
    lines.extend(
        [
            "",
            "## 额外生成的成本和结果",
            "",
            "| 方法 | 2,048 时截断 | 4,096 时截断 | 多写后正常结束 | 多写后十测全过 | 新增输出 token 数 | 总输出增幅 |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for a, v in merged.items():
        lines.append(
            f"| {LABELS[a]} | {v['cut2']}（{v['cut2'] / 2976:.2%}） | {v['cut4']}（{v['cut4'] / 2976:.2%}） | {v['cut2'] - v['cut4']} | {v['late']} | {v['cost4'] - v['cost2']:,} | {v['cost4'] / v['cost2'] - 1:.2%} |"
        )
    lines.extend(
        [
            "",
            "只统计在 2,049 至 4,096 之间生成停止标记的回答。程序在任一测试上明确答错就归入答错，其次按运行出错、超时归类。各列互斥。",
            "",
            "| 方法 | 十测全过 | 程序无效 | 明确答错 | 运行出错 | 超时 |",
            "|---|---:|---:|---:|---:|---:|",
        ]
    )
    for a, v in merged.items():
        lines.append(
            f"| {LABELS[a]} | {v['late']} | {v['late_invalid']} | {v['late_wrong']} | {v['late_runtime']} | {v['late_timeout']} |"
        )
    lines.extend(
        [
            "",
            "## 上次被截断的 946 个抽样位置",
            "",
            "按训练种子、方法、题号和抽样序号与旧记录匹配。这里的每份回答均从题目重新生成。这些位置重新抽样后可能在较短预算内就通过，最后一列单列延长上限带来的新增通过。各方法上次截断的题目构成不同，比较方法用完整开发集。",
            "",
            "| 方法 | 上次截断数 | 本次正常停止 | 本次 2,048 内通过 | 本次 4,096 内通过 | 其中超过 2,048 才通过 |",
            "|---|---:|---:|---:|---:|---:|",
        ]
    )
    for a, v in merged.items():
        lines.append(
            f"| {LABELS[a]} | {v['historical_cut']} | {v['old_cut_stopped']} | {v['old_cut_pass2']} | {v['old_cut_pass4']} | {v['old_cut_pass4'] - v['old_cut_pass2']} |"
        )
    lines.extend(
        [
            "",
            "93 道开发题与训练题分开，曾用于离线回放。结论限于这两个训练种子和这次开发集筛查。推理时提高了输出上限并换用新抽样编号，训练权重保持不变。",
            "",
            "生成进程完成 93 道题后，Python 的多进程资源跟踪器在退出清理时报告 KeyError。六个生成任务及判题任务退出码均为零。已逐批核对回答数、抽样编号、停止标记、文件摘要和十测判题记录。",
            "",
            "[逐题计数](questions.csv) · [历史截断位置](old_truncated_slots.csv) · [原始汇总与区间](summary.json) · [评测方案](plan.json) · [复算代码](../../../experiments/verified_group_4096/length_report.py)",
        ]
    )
    dest = OUT / "RESULTS_zh.md"
    tmp = dest.with_suffix(".tmp")
    tmp.write_text("\n".join(lines) + "\n")
    tmp.replace(dest)
    print(dest.read_text())


if __name__ == "__main__":
    report()
