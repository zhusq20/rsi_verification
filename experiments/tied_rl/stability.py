"""Check the three completed paired runs and interpret their endpoint contrasts."""

import csv
import hashlib
import json
from pathlib import Path
from statistics import mean, stdev
import sys
import time

ROOT = Path(__file__).resolve().parents[2] / "runs/full_rl"
QUEUE = ROOT / "tied-replications-01"
RUNS = {s: ROOT / ("tied-01" if s == 42 else f"tied-01-s{s}") for s in (42, 142, 242)}
GROUPS = {
    ("train", "eligible"): (80, "预先选定的 80 道训练题"),
    ("train", "all"): (383, "全部 383 道训练题"),
    ("test", "all"): (93, "全部 93 道留出题"),
    ("test", "eligible"): (20, "符合筛选条件的 20 道留出题"),
}
LABELS = {
    "E-F": "只改满分组与只改有分差组之差",
    "E-A": "只改满分组的收益",
    "F-A": "只改有分差组的收益",
    "C-A": "两类都改的收益",
    "C-E": "在 E 上再改有分差组的收益",
    "interaction": "交互作用（C−E−F+A）",
}


def read(path):
    return json.loads(path.read_text())


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def table(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def key(row):
    return row["split"], row["band"], row["contrast"]


def audit(seed):
    root = RUNS[seed]
    plan = read(root / "plan.json")
    assert plan["seed"] == seed and plan["steps"] == 383
    if seed != 42:
        assert (
            digest(root / "plan.json") == read(QUEUE / "plan.json")["plans"][str(seed)]
        )
    marker = read(root / "complete.json")
    assert marker["checked"] and marker["steps"] == 383
    assert marker["report"] == digest(root / "RESULTS_zh.md")
    for path, checksum in read(root / "results.json").items():
        assert digest(root / path) == checksum, (seed, path)
    assert digest(root / "eligibility.json") == digest(RUNS[42] / "eligibility.json")
    for arm in "AEFC":
        folder = root / arm
        assert read(folder / "complete.json") == {"arm": arm, "step": 383}
        assert len(list(folder.glob("audit-*.json"))) == 383
        assert len(list(folder.glob("answers-*.jsonl"))) == 119
        for step in plan["checkpoints"]:
            assert read(folder / f"verified-{step}.json")["meta"] == digest(
                folder / f"model-{step}.json"
            )
    strata = read(root / "eligibility.json")
    scores = {qid: {} for qid in strata}
    for row in table(root / "questions.csv"):
        arm = row["model"]
        if arm == "base":
            continue
        score = float(row["full"])
        item = scores[row["id"]]
        assert arm not in item and 0 <= score <= 1 and (64 * score).is_integer()
        item[arm] = score
    assert all(set(r) == set("AEFC") for r in scores.values())
    rates = {}
    effects = {}
    records = {
        key(r): r for r in table(root / "contrasts.csv") if r["metric"] == "full"
    }
    for group, (n, _) in GROUPS.items():
        split, band = group
        ids = [
            q
            for q, v in strata.items()
            if v["split"] == split and (band == "all" or v[band])
        ]
        assert len(ids) == n
        m = {a: mean(scores[q][a] for q in ids) for a in "AEFC"}
        rates[group] = m
        for tag in LABELS:
            delta = (
                (m["C"] - m["E"]) - (m["F"] - m["A"])
                if tag == "interaction"
                else m[tag[0]] - m[tag[2]]
            )
            k = (*group, tag)
            r = records[k]
            assert n == int(r["n"]) and abs(delta - float(r["estimate"])) < 1e-10, (
                seed,
                k,
            )
            effects[k] = tuple(100 * float(r[c]) for c in ("estimate", "lo", "hi"))
    return rates, effects


def direction(values):
    if min(values) > 0:
        return "三次均为正"
    if max(values) < 0:
        return "三次均为负"
    if min(values) < 0 < max(values):
        return "不同种子的方向相反"
    return "至少一次差值为零"


def render(data, aggregate):
    lines = [
        "# 满分组学习信号的三次训练复现",
        "",
        "每道题生成四份程序。A 始终用一条测试打分。如果至少一份程序通过前四条测试，"
        "E 仅在四份都通过单测时改用四测，F 仅在单测已有分差时改用四测，C 在两类情况下都改用四测。",
        "",
        "第 383 步，每个分支在每题上另生成 64 份程序。八测全过率的分母包含无效和截断的程序。"
        "按题等权计算每次训练的结果，再按种子等权汇总。表中差值及其区间的单位均为百分点。",
        "",
    ]
    for group, (_, title) in GROUPS.items():
        lines.extend(["## " + title, ""])
        rows = []
        for tag, label in LABELS.items():
            k = (*group, tag)
            triples = [effects[k] for _, effects in data.values()]
            vals = [v for v, _, _ in triples]
            stats = [mean(vals[1:]), mean(vals), stdev(vals)]
            columns = ["seed42", "seed142", "seed242", "new_mean", "mean", "seed_sd"]
            for c, v in zip(columns, vals + stats, strict=True):
                assert abs(100 * float(aggregate[k][c]) - v) < 1e-8, (k, c)
            name = "交互" if tag == "interaction" else tag.replace("-", "−")
            if tag in ("E-F", "E-A", "interaction", "C-A"):
                pos = sum(lo > 0 for _, lo, _ in triples)
                neg = sum(hi < 0 for _, _, hi in triples)
                lines += [
                    f"- **{label}** {direction(vals)}，新增两次平均 {stats[0]:+.2f}。"
                    f"三个按题区间中，{pos} 个全为正，{neg} 个全为负，{3 - pos - neg} 个包含零。"
                ]
            cells = [f"{v:+.2f} [{lo:+.2f}, {hi:+.2f}]" for v, lo, hi in triples]
            rows.append(
                "|"
                + "|".join(
                    [
                        name,
                        *cells,
                        f"{stats[0]:+.2f}",
                        f"{stats[1]:+.2f}",
                        f"{stats[2]:.2f}",
                    ]
                )
                + "|"
            )
        lines.extend(
            [
                "",
                "|差值|42 [95% 区间]|142 [95% 区间]|242 [95% 区间]|新增两次均值|三次均值|种子标准差|",
                "|---|---:|---:|---:|---:|---:|---:|",
                *rows,
                "",
                "|八测全过率|42|142|242|三次均值|",
                "|---|---:|---:|---:|---:|",
            ]
        )
        for arm in "AEFC":
            rates = [r[group][arm] for r, _ in data.values()]
            lines.append(
                f"|{arm}|" + "|".join(f"{v:.2%}" for v in rates + [mean(rates)]) + "|"
            )
        lines.append("")
    lines.extend(
        [
            "## 如何解读",
            "",
            "主比较为预选 80 道训练题的 E−F。E−A 衡量单独恢复满分组信号相对单测基线的收益。"
            "交互项为 (C−E)−(F−A)，正值表示已有满分组修正时，再改有分差组带来的增量更大。主比较以外均为探索性分析。",
            "",
            "各次 95% 区间用同一批题配对重抽 5,000 次得到，只描述固定模型的跨题波动。"
            "种子标准差使用三个点估计的样本标准差。只有三次训练，方向一致也不能精确估计重训误差。"
            "三次共用题目划分与评测编号。93 道留出题没有参与训练，重复评测仍是同一批题。"
            "各分支实际更新量可不同，八测全过也不能保证程序在所有输入上正确。",
            "",
            "[固定计划](plan.json) · [总表](contrasts.csv) · "
            + " · ".join(
                f"[种子 {s}](../{root.name}/RESULTS_zh.md)" for s, root in RUNS.items()
            ),
            "",
        ]
    )
    return "\n".join(lines)


def main():
    if sys.argv[1:] == ["--wait"]:
        while not (QUEUE / "complete.json").exists():
            time.sleep(60)
    marker = read(QUEUE / "complete.json")
    assert marker["checked"] and marker["seeds"] == list(RUNS)
    assert digest(QUEUE / "RESULTS_zh.md") == marker["report"]
    data = {s: audit(s) for s in RUNS}
    aggregate = {
        key(r): r for r in table(QUEUE / "contrasts.csv") if r["metric"] == "full"
    }
    report = render(data, aggregate)
    path = QUEUE / "STABILITY_zh.md"
    tmp = path.with_suffix(".tmp")
    tmp.write_text(report)
    tmp.replace(path)
    print(path)


if __name__ == "__main__":
    main()
