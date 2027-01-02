"""Only analyze a complete, paired set of endpoints."""

import numpy as np
from design import OUT, digest, read, save
from metrics import output
from protocol import (
    DRAWS,
    SEEDS,
    ARMS,
    JOBS,
    METRICS,
    CONTRASTS,
    BOOT,
    RNG,
    frozen,
    tasks,
    part,
    checked,
)


def rates(rows):
    assert len(rows) == DRAWS
    scores = [r["scores"] for r in rows]
    return dict(
        full=scores.count("P" * 8) / DRAWS,
        audit=sum(s[4:] == "PPPP" for s in scores) / DRAWS,
        truncated=sum(not r["stopped"] for r in rows) / DRAWS,
        invalid=scores.count("I" * 8) / DRAWS,
        timeout=sum("T" in s for s in scores) / DRAWS,
        runtime=sum("R" in s for s in scores) / DRAWS,
    )


def collect(qs):
    plan = digest(OUT / "plan.json")
    values = {}
    for key, (s, a) in JOBS.items():
        marker = read(OUT / key / "done.json")
        assert marker["plan"] == plan and marker["key"] == key
        files = {}
        group = []
        for i, batch, first in tasks(qs):
            path = part(key, i)
            files[path.name] = digest(path)
            rows = checked(path, batch, first)
            for j, q in enumerate(batch):
                group.append(
                    dict(
                        id=q["id"],
                        seed=s,
                        arm=a,
                        **rates(rows[j * DRAWS : (j + 1) * DRAWS]),
                    )
                )
        assert marker["files"] == files and [r["id"] for r in group] == [
            q["id"] for q in qs
        ]
        values[s, a] = group
    return values


def contrasts(values):
    n = len(values[42, "E"])
    weights = np.random.default_rng(RNG).multinomial(n, np.full(n, 1 / n), BOOT) / n
    for m in METRICS:
        for c in CONTRASTS:
            a, b = c.split("-")
            delta = np.array(
                [
                    [
                        r[m] - t[m]
                        for r, t in zip(values[s, a], values[s, b], strict=True)
                    ]
                    for s in SEEDS
                ]
            )
            for name, d in zip(
                [*SEEDS, "mean"], [*delta, delta.mean(axis=0)], strict=True
            ):
                lo, hi = np.percentile(weights @ d, [2.5, 97.5])
                yield dict(
                    metric=m,
                    contrast=c,
                    seed=name,
                    diff=d.mean(),
                    lo=lo,
                    hi=hi,
                    seed_sd=delta.mean(axis=1).std(ddof=1) if name == "mean" else "",
                )


def report():
    qs = frozen()
    values = collect(qs)
    output(OUT / "questions.csv", [r for group in values.values() for r in group])
    means = [
        dict(
            seed=s, arm=a, **{m: np.mean([r[m] for r in values[s, a]]) for m in METRICS}
        )
        for s in SEEDS
        for a in ARMS
    ]
    output(OUT / "means.csv", means)
    stats = list(contrasts(values))
    output(OUT / "contrasts.csv", stats)
    primary = next(
        r
        for r in stats
        if r["metric"] == "full" and r["contrast"] == "E-F" and r["seed"] == "mean"
    )
    if primary["lo"] > 0:
        result = "区间完全高于零，支持 E 在本题集上优于 F。"
    elif primary["hi"] < 0:
        result = "区间完全低于零，结果与 E 优于 F 的预期相反。"
    else:
        result = "区间包含零，无法确认 E 优于 F，也不能据此判断二者等效。"
    lines = [
        "# 独立新题评测",
        "",
        f"共 {len(qs)} 题，每题每个模型生成 {DRAWS} 次。全部 {len(qs) * len(JOBS) * DRAWS:,} 次生成均计入分母。",
        "",
        f"主比较为八测全过率 E−F，三种子均值 {100 * primary['diff']:+.2f} 个百分点，按题配对 95% 区间 [{100 * primary['lo']:+.2f}, {100 * primary['hi']:+.2f}]。{result}",
        "",
        "|训练种子|分支|八测全过|后四测全过|截断|无效（含截断）|超时|运行错误|",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for r in means:
        lines.append(
            f"|{r['seed']}|{r['arm']}|" + "|".join(f"{r[m]:.2%}" for m in METRICS) + "|"
        )
    lines += [
        "",
        "各项八测全过率差值和区间的单位为百分点。除三种子平均 E−F 外均为探索性结果。",
        "",
        "|对比|种子|差值|按题 95% 区间|",
        "|---|---|---:|---:|",
    ]
    for r in stats:
        if r["metric"] == "full":
            lines.append(
                f"|{r['contrast']}|{r['seed']}|{r['diff'] * 100:+.2f}|[{r['lo'] * 100:+.2f}, {r['hi'] * 100:+.2f}]|"
            )
    lines += [
        "",
        f"同题三个种子及四分支一起重抽 {BOOT:,} 次。区间只描述固定模型的跨题波动。题目公开，无法排除预训练接触。八测全过不保证所有输入都正确。",
        "",
        "[完整比较](contrasts.csv) · [逐题数据](questions.csv) · [固定计划](plan.json)",
        "",
    ]
    path = OUT / "RESULTS_zh.md"
    tmp = path.with_suffix(".tmp")
    tmp.write_text("\n".join(lines))
    tmp.replace(path)
    save(
        OUT / "complete.json",
        dict(
            checked=True,
            hashes={
                f: digest(OUT / f)
                for f in [
                    "plan.json",
                    "questions.csv",
                    "means.csv",
                    "contrasts.csv",
                    path.name,
                ]
            },
        ),
    )


if __name__ == "__main__":
    report()
