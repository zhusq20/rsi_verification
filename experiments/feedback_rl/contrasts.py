"""Post-training paired contrasts. Reads only completed runs, never controls training."""

import json
import time
import sys
from itertools import product
from functools import lru_cache

import numpy as np
from design import (
    ROOT,
    SEEDS,
    BATCHES,
    RANKS,
    MODES,
    VISITS,
    assignment,
    dump,
    questions,
)


def read(path):
    return json.loads(path.read_text())


@lru_cache(None)
def ids(split):
    return sorted(questions(split))


@lru_cache(None)
def rows(seed, arm):
    folder = ROOT / str(seed) / arm / "evaluation"
    assert read(folder / "complete.json")["generated"] == 605 * 16
    records = read(folder / "by_question.json")
    assert set(records) == set(ids("eval") + ids("train"))
    return records


def values(seed, arm, split, key):
    data = rows(seed, arm)
    return np.array([data[i][key] for i in ids(split)], float)


def interval(point, draws):
    lo, hi = np.quantile(draws, [0.025, 0.975])
    return dict(mean=float(point), lo=float(lo), hi=float(hi))


def paired(x, samples):
    return interval(x.mean(), x[samples].mean(axis=1))


def switch_effect(switch, stay, selected, rng):
    diff = switch - stay
    x, y = diff[selected], diff[~selected]
    dx = x[rng.integers(len(x), size=(5000, len(x)))].mean(axis=1)
    dy = y[rng.integers(len(y), size=(5000, len(y)))].mean(axis=1)
    return dict(
        selected=interval(x.mean(), dx),
        other=interval(y.mean(), dy),
        did=interval(x.mean() - y.mean(), dx - dy),
        selected_switch=float(switch[selected].mean()),
        selected_stay=float(stay[selected].mean()),
    )


def ready():
    if not (ROOT / "metrics.json").exists():
        return False
    keys = read(ROOT / "metrics.json")
    if not (ROOT / "P1_PAUSED.json").exists():
        return len(keys) == 62
    return all(
        f"{seed}/{arm}" in keys
        for seed in SEEDS
        for arm in ("base", "p2/trunk", "p2/stay", "p2/switch")
    )


def analyze():
    rng = np.random.default_rng(121225)
    draws = rng.integers(93, size=(5000, 93))
    paused = (ROOT / "P1_PAUSED.json").exists()
    grid = [] if paused else list(product(BATCHES, RANKS))
    summary = read(ROOT / "metrics.json")
    assert ready()
    results = {}
    costs = dict(p1=0.0, p2=0.0, evaluation=0.0)
    for name in summary:
        d = ROOT / name
        costs["evaluation"] += (
            read(d / "evaluation" / "complete.json")["seconds"] / 3600
        )
        if d.name != "base":
            costs[d.parent.name] += read(d / "cost.json")["training_gpu_hours"]
    for seed in SEEDS:
        baseline = values(seed, "base", "eval", "strict")
        p1 = {}
        for n, k in grid:
            key = f"n{n}-k{k}"
            sub = {}
            for mode in MODES:
                arm = f"p1/{key}-{mode}"
                d = ROOT / str(seed) / arm
                last = read(d / "complete.json")
                assert last["step"] * n == 512 * VISITS
                if mode == "limited":
                    assert last["max_spent"] <= 0.04 + 1e-9
                sub[mode] = values(seed, arm, "eval", "strict")
            entry = {}
            for mode, ref, array in (
                ("limited", "base", baseline),
                ("limited", "null", sub["null"]),
                ("clean", "base", baseline),
                ("limited", "clean", sub["clean"]),
            ):
                entry[mode + "_minus_" + ref] = paired(sub[mode] - array, draws)
            entry["clean_signal_over_noise_rms"] = read(
                ROOT / str(seed) / "p1" / f"{key}-clean" / "cost.json"
            )["mean_update_over_noise_rms"]
            p1[key] = entry
        chosen = set(assignment(seed)["switch"])
        selected = np.array([q in chosen for q in ids("train")])
        assert selected.sum() == 256
        p2 = {}
        for key in ("R", "M", "shared", "run_fail", "preference"):
            switch, stay = (
                values(seed, "p2/" + a, "train", key) for a in ["switch", "stay"]
            )
            p2[key] = switch_effect(switch, stay, selected, rng)
            p2[key]["selected_trunk"] = float(
                values(seed, "p2/trunk", "train", key)[selected].mean()
            )
        p2["strict_new_switch_minus_stay"] = paired(
            values(seed, "p2/switch", "eval", "strict")
            - values(seed, "p2/stay", "eval", "strict"),
            draws,
        )
        results[seed] = dict(p1=p1, p2=p2)
    stem = "paired_p2" if paused else "paired"
    dump(
        ROOT / f"{stem}.json",
        dict(seeds=results, gpu_hours=costs, bootstrap_draws=5000),
    )

    def show(obj):
        return (
            f"{obj['mean'] * 100:+.2f} [{obj['lo'] * 100:+.2f}, {obj['hi'] * 100:+.2f}]"
        )

    lines = [
        "# P1 和 P2 配对比较",
        "",
        "差值和区间单位为百分点。对同题的 16 份回答先求平均，按题配对重采样 5000 次，报告 95% 百分位区间。两个训练种子分列。区间未包含重训波动，也未对多重比较校正。",
        "",
        "## P1 新题严格 pass@1",
        "",
        "信噪比参照取无噪声对照的投影更新范数除以理论噪声均方根，再逐步平均。各组训练轨迹不同，该值不能直接度量带噪组梯度的方向是否正确。",
        "",
        "| 种子 | 每步题数 | 秩 | 信噪比参照 | 带噪减起点 | 带噪减无奖励 | 无噪声减起点 |",
        "|---|---|---|---|---|---|---|",
    ]
    if paused:
        lines = lines[:4]
        lines[0] = "# P2 配对比较"
    for n, k in grid:
        for seed in SEEDS:
            e = results[seed]["p1"][f"n{n}-k{k}"]
            lines.append(
                f"| {seed} | {n} | {k} | {e['clean_signal_over_noise_rms']:.3f} | {show(e['limited_minus_base'])} | {show(e['limited_minus_null'])} | {show(e['clean_minus_base'])} |"
            )
    lines += [
        "",
        "## P2 换测分支减保持分支",
        "",
        "按原 S 计算 R，负值表示相对偏向 H。差中差为抽中题的分支差减去其余题的分支差。两组题内分别按题重采样。",
        "",
        "| 种子 | 指标 | 换测分支抽中题 | 保持分支抽中题 | 抽中题分支差 | 其余题分支差 | 差中差 |",
        "|---|---|---|---|---|---|---|",
    ]
    for seed in SEEDS:
        for key in ("R", "M", "shared", "run_fail", "preference"):
            e = results[seed]["p2"][key]
            lines.append(
                f"| {seed} | {key} | {e['selected_switch']:.2%} | {e['selected_stay']:.2%} | {show(e['selected'])} | {show(e['other'])} | {show(e['did'])} |"
            )
    lines += [
        "",
        f"按日志计，P1 训练 {costs['p1']:.2f} GPU 时，P2 训练 {costs['p2']:.2f} GPU 时，冻结评测 {costs['evaluation']:.2f} GPU 时。训练成本未计启动和步间等待。",
    ]
    if paused:
        lines[-1] = lines[-1].replace("P1 训练 0.00 GPU 时，", "")
    tmp = ROOT / f"{stem}.tmp"
    tmp.write_text("\n".join(lines) + "\n")
    tmp.replace(ROOT / f"{stem.upper()}_zh.md")


if __name__ == "__main__":
    if "--wait" in sys.argv:
        while not ready():
            time.sleep(45)
    analyze()
