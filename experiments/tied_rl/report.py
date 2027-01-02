"""Compute the preplanned P0 contrasts and a readable endpoint summary."""

import csv
from design import OUT, STEPS, CHECKS, SEED, digest, read, save
import diagnostics
import metrics
from trajectory import roll

MODELS = ["base", "A", "E", "F", "C"]
TESTS = {
    "E-F": [0, 0, 1, -1, 0],
    "E-A": [0, -1, 1, 0, 0],
    "F-A": [0, -1, 0, 1, 0],
    "C-A": [0, -1, 0, 0, 1],
    "C-E": [0, 0, -1, 0, 1],
    "interaction": [0, 1, -1, -1, 1],
}


def csvrows(name):
    with (OUT / name).open() as f:
        return list(csv.DictReader(f))


def summary():
    means = csvrows("means.csv")
    contrasts = csvrows("contrasts.csv")
    diagnostics_rows = csvrows("diagnostics.csv")

    def effect(tag, split="train", band="eligible"):
        (r,) = (
            r
            for r in contrasts
            if (r["split"], r["band"], r["metric"], r["contrast"])
            == (split, band, "full", tag)
        )
        point, lo, hi = [100 * float(r[k]) for k in ("estimate", "lo", "hi")]
        note = (
            "区间包含零，方向仍不确定"
            if lo <= 0 <= hi
            else ("区间全为正" if lo > 0 else "区间全为负")
        )
        return f"**{point:+.2f} 个百分点**，95% 区间 [{lo:+.2f}, {hi:+.2f}]，{note}"

    text = [
        "# 单独恢复满分组的学习信号",
        "",
        f"在预先选定的 80 道训练题上，只改满分组相对始终单测的八测全过率差（E−A）为 {effect('E-A')}。",
        "",
        f"只改满分组与只改已有分差组的差值（E−F，预定主比较）为 {effect('E-F')}。",
        "",
        f"在全部 93 道留出题上，E−A 为 {effect('E-A', 'test', 'all')}。",
        "",
        "第 383 步，每题独立生成 64 份。分母包含无效和截断。八测全过只代表通过已有测试。A 始终单测，E 只改原满分组，F 只改原有分差组，C 两者都改。均要求同组至少出现一份四测通过者才改用四测。",
        "",
    ]
    for split, band, label in [
        ("train", "eligible", "主分析训练题"),
        ("train", "all", "全部训练题"),
        ("test", "eligible", "符合主分析条件的留出题"),
        ("test", "all", "全部留出题"),
    ]:

        def subset(table):
            return [r for r in table if r["split"] == split and r["band"] == band]

        rows = subset(means)
        cuts = {r["model"]: float(r["cutoff"]) for r in subset(diagnostics_rows)}
        text += [
            f"## {label}（{rows[0]['n']} 题）",
            "",
            "|分支|八测全过|部分解|仅看后四测全过|截断|",
            "|---|---:|---:|---:|---:|",
        ]
        for r in rows:
            a = r["model"]
            text.append(
                f"|{a}|{float(r['full']):.2%}|{float(r['partial']):.2%}|{float(r['audit']):.2%}|{cuts[a]:.2%}|"
            )
        text += ["", "|八测全过率差|百分点|按题配对 95% 区间|", "|---|---:|---:|"]
        for r in subset(contrasts):
            if r["metric"] == "full":
                text.append(
                    f"|{r['contrast']}|{float(r['estimate']) * 100:+.2f}|[{100 * float(r['lo']):+.2f}, {100 * float(r['hi']):+.2f}]|"
                )
        text.append("")
    text += [
        f"主比较为 80 道训练题上的 E−F。E−A 衡量单独恢复满分组信号相对始终单测的收益，交互项为 C−E−F+A。其余比较属于探索性结果。区间由 5,000 次按题配对重抽得到，只反映固定模型下的跨题波动。训练种子为 {SEED}，各组有效更新量可能不同。",
        "",
        "[训练轨迹汇总](training-windows.csv) · [完整差值](contrasts.csv) · [生成诊断](diagnostics.csv) · [方案](plan.json)",
    ]
    temp = OUT / "RESULTS_zh.tmp"
    temp.write_text("\n".join(text) + "\n")
    temp.replace(OUT / "RESULTS_zh.md")


def report():
    plan = read(OUT / "plan.json")
    arms = "".join(plan["arms"])
    assert arms in ("EF", "ACEF") and plan["seed"] == SEED
    assert digest(OUT / "eligibility.json") == plan["eligibility"]
    assert digest(OUT.parent / "partial-02" / "plan.json") == plan["source_plan"]
    metrics.report(MODELS, TESTS)
    diagnostics.report(MODELS)
    series, compare = roll(STEPS, "AEFC")
    metrics.output(OUT / "training-steps.csv", series)
    metrics.output(OUT / "training-windows.csv", compare)
    from verify import verify

    verify(arms)
    for a in arms:
        for j in CHECKS:
            assert read(OUT / a / f"verified-{j}.json")["meta"] == digest(
                OUT / a / f"model-{j}.json"
            )
    summary()
    save(
        OUT / "complete.json",
        dict(
            steps=STEPS, arms=arms, checked=True, report=digest(OUT / "RESULTS_zh.md")
        ),
    )


if __name__ == "__main__":
    report()
