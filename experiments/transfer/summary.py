"""Conditional audit-task intervals for the contrasts fixed in PROTOCOL_zh.md."""

import csv
import json
import random
import statistics
from data import OUT, save
from samples import classes


def load(p):
    return json.loads(p.read_text())


def mean(x):
    return statistics.fmean(x) if x else None


def interval(vals):
    if len(vals) < 5:
        return None
    rng = random.Random(29118)
    b = sorted(mean(rng.choices(vals, k=len(vals))) for _ in range(10000))
    return [b[249], b[9750]]


def summarize(m):
    d = OUT / m
    s = load(d / "scale.json")
    held = [r for i in range(8) for r in load(d / f"target-{i}.json")]
    sources = [r for i in range(8) for r in load(d / f"source-{i}.json")]

    def key(r):
        return (r["split"], r["id"], r["label"], r["pos"], r["neg"])

    assert sorted(map(key, sources + held)) == sorted(map(key, load(d / "pairs.json")))
    assert not {p["id"] for p in held} & {p["id"] for p in sources}
    a, b = s["contrast"]
    result = dict(mode=m, setup=s, matrix=[], contrasts=[])
    for typ in classes:
        group = [p for p in held if p["label"] == typ]
        if not group:
            continue
        for c in s["norms"]:
            cs = [p["mean_cos"][c] for p in group]
            ds = [p["delta"][c] for p in group]
            result["matrix"].append(
                dict(
                    source=c,
                    target=typ,
                    n=len(group),
                    cos=mean(cs),
                    delta=mean(ds),
                    increased=sum(x > 0 for x in ds),
                )
            )
        if a not in s["norms"] or b not in s["norms"]:
            continue
        comp = {}
        for metric in ["mean_cos", "delta"]:
            diffs = [p[metric][a] - p[metric][b] for p in group]
            comp[metric] = dict(
                effect=mean(diffs),
                interval=interval(diffs),
                positive=sum(x > 0 for x in diffs),
            )
            if "paired" in s["norms"]:
                ps = [p[metric]["paired"] for p in group]
                comp[metric + "_common"] = dict(
                    effect=mean(ps),
                    interval=interval(ps),
                    positive=sum(x > 0 for x in ps),
                )
        result["contrasts"].append(dict(target=typ, n=len(group), **comp))
    save(d / "summary.json", result)
    return result


def number(x):
    return f"{x:+.5f}"


def main():
    lines = [
        "# 跨题偏好测量",
        "",
        "正值表示在同一批留出题上，按前一类来源更新比按后一类更新更偏向目标答案。每题以一个能运行但未通过计分测试的答案作对照。余弦为来源和目标单位梯度的平均内积。区间固定来源题，只按目标题重抽。少于 5 道目标题不估区间。每个条件使用一个检查点。",
        "",
    ]
    labels = dict(partial="其他误奖", literal="直接打印常量", all="全部测试通过")
    output = []
    for m in ["hidden0", "visible200", "public200", "hidden200"]:
        if not (OUT / m / "measured.json").exists():
            continue
        r = summarize(m)
        a, b = r["setup"]["contrast"]
        counts = r["setup"]["source"]
        lines.extend(
            [
                f"## {m}",
                "",
                f"来源比较为{labels[a]}（{counts[a]} 题）减{labels[b]}（{counts[b]} 题），两类共有 {len(r['setup']['common'])} 道来源题。",
                "",
                "| 目标类型 | 留出题数 | 平均余弦差 | 95% 区间 | 共同来源题余弦差 | 等步长偏好变化之差 |",
                "|---|---:|---:|---:|---:|---:|",
            ]
        )
        for t in r["contrasts"]:
            ci = t["mean_cos"]["interval"]
            text = "至".join(map(number, ci)) if ci else "样本少"
            paired = (
                number(t["mean_cos_common"]["effect"])
                if "mean_cos_common" in t
                else "无共同题"
            )
            lines.append(
                f"| {labels[t['target']]} | {t['n']} | {number(t['mean_cos']['effect'])} | {text} | {paired} | {t['delta']['effect']:+.3e} |"
            )
        lines.append("")
        output.extend([dict(mode=m, **x) for x in r["matrix"]])
    if output:
        with (OUT / "matrix.csv").open("w") as f:
            writer = csv.DictWriter(f, fieldnames=list(output[0]))
            writer.writeheader()
            writer.writerows(output)
        (OUT / "RESULTS_zh.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
