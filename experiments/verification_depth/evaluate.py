"""After each endpoint, recheck all positive programs. Write only into the sweep."""

import sys
import time
from collections import Counter
import numpy as np
from experiments.hidden_confirm import analyze
from online import service
from study import (
    DEPTHS,
    LAST,
    PLAN,
    RUN,
    SEEDS,
    file,
    read,
    sha,
    source,
    verify,
    write,
)


def export(seed, k):
    plan = verify()
    root = source(seed, k)
    arm = f"sequential{k}"
    out = RUN / str(seed) / arm
    out.mkdir(exist_ok=True, parents=True)
    expected = plan["shared_plan"] if k == 4 else sha(PLAN)
    assert (root / "generated.json").exists()
    if k != 4 and not (root / "result.json").exists():
        analyze.score(seed, arm)
    result = read(root / "result.json")
    assert (result["seed"], result["arm"], result["plan"]) == (seed, arm, expected)
    assert (
        result["analysis_sha"] == plan["code"]["experiments/hidden_confirm/analyze.py"]
    )
    t = result["train"]
    assert t["positive"] == t["pairs"] == t["groups"] and t["generated"] == 102400
    extra = Counter()
    started = time.monotonic()
    with service("retest") as judge:
        for step in range(1, LAST + 1):
            path = root / f"batch-{step}.json"
            info = read(root / f"step-{step}.json")
            assert sha(path) == info["batch_sha"] and info["plan"] == expected
            data = read(path)
            analyze.check_batch(data, info)
            pos = [r for r in data["rows"] if r["adv"] > 0]
            audit = read(root / f"audit-{step}.json")
            masks = analyze.masks(out / f"retest-{step}.json", judge, pos, 8)
            assert len(pos) == len(audit) == len(masks)
            first = iter(masks)
            for i, row in enumerate(data["rows"]):
                if row["adv"] > 0:
                    mask = next(first)
                    extra["retest_disagreement"] += any(
                        mask[j - 1] != "1"
                        for a, j, _ in data["decision"]["trail"]
                        if a == i
                    )
            extra.update(
                strict=sum(
                    m + a == "1" * 10 for m, a in zip(masks, audit, strict=True)
                ),
                pass_audit=audit.count("11"),
                checked=len(pos),
                retest_calls=8 * len(pos),
                clipped=int(info["update"]["norm"] > 1),
            )
            if step % 50 == 0:
                print("RECHECK", step, flush=True)
    assert (
        extra["checked"] == t["positive"]
        and extra["pass_audit"] == t["positive"] - t["audit_failed"]
    )
    write(
        out / "depth.json",
        dict(
            seed=seed,
            k=k,
            plan=sha(PLAN),
            result_sha=sha(root / "result.json"),
            recheck_seconds=time.monotonic() - started,
            **extra,
        ),
    )
    print("DEPTH", seed, k, dict(extra), flush=True)


def report():
    verify()
    ids = list(file("eval-prompts.json"))
    values = {}
    metrics = {}
    digest = sha(PLAN)
    lines = [
        "# 主线实验二 · 验证深度与学习机会",
        "",
        "每个种子每个深度训练 800 批，生成 102,400 份程序。开发集每题 16 答，以十测全过的比例估计单次成功率。所有失败保留在分母。",
        "",
        "| 种子 | K | 正样本数 | 两测审计通过率 | 十测全过正样本数 | 开发集单次成功率 | 训练查询 | 更新步数 | 训练截断率 | 生成 token 数 | 训练小时 |",
        "|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for k in DEPTHS:
        vals = []
        for s in SEEDS:
            x = read(RUN / str(s) / f"sequential{k}" / "depth.json")
            fp = source(s, k) / "result.json"
            assert x["plan"] == digest and x["result_sha"] == sha(fp)
            r = read(fp)
            d, t = r["dev"], r["train"]
            vals.append([d["by_question"][q] for q in ids])
            metrics[f"{s}/{k}"] = dict(**x, train=t, pass1=d["pass1"])
            lines.append(
                f"| {s} | {k} | {t['positive']} | {x['pass_audit'] / x['checked']:.2%} | {x['strict']} | {d['pass1']:.2%} | {t['calls']} | {t['updates']} | {t['truncated'] / t['generated']:.2%} | {t['tokens']} | {t['seconds'] / 3600:.2f} |"
            )
        values[k] = np.array(vals)
    lines += [
        "",
        "| K | 两种子平均审计通过率 | 每种子平均十测全过正样本数 | 两种子平均开发集成功率 |",
        "|---|---|---|---|",
    ]
    for k in DEPTHS:
        rows = [metrics[f"{s}/{k}"] for s in SEEDS]
        lines.append(
            f"| {k} | {np.mean([r['pass_audit'] / r['checked'] for r in rows]):.2%} | {np.mean([r['strict'] for r in rows]):.1f} | {values[k].mean():.2%} |"
        )
    contrasts = {}
    lines += [
        "",
        "开发集差值以百分点计，主比较为 8 测减 1 测。相邻比较为探索性结果。按题配对重抽 5,000 次，区间仅反映跨题波动。",
        "",
    ]
    for a, b in ((8, 1), (2, 1), (4, 2), (8, 4)):
        diff = analyze.paired(values[a] - values[b])
        contrasts[f"{a}-{b}"] = diff
        mu, lo, hi = [100 * x for x in diff["mean"]]
        lines.append(
            f"- K={a} 减 K={b} 为 {mu:+.2f}，95% 区间 [{lo:+.2f}, {hi:+.2f}]。"
        )
    lines += [
        "",
        "选择时只用前八测。训练后重判前八测并合并留出两测。重判与原记录不一致的正样本数、审计成本和分种子差值见 [summary.json](summary.json)。十测全过仍可能漏错。93 题仅作开发筛查。",
    ]
    write(RUN / "summary.json", dict(plan=digest, metrics=metrics, contrasts=contrasts))
    tmp = RUN / "RESULTS.tmp"
    tmp.write_text("\n".join(lines) + "\n")
    tmp.replace(RUN / "RESULTS_zh.md")


if __name__ == "__main__":
    if len(sys.argv) == 1:
        report()
    else:
        export(*map(int, sys.argv[1:]))
