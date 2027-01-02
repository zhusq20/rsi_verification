"""Recompute all published advantages and produce per-window training diagnostics."""

import csv
import math
import os
import sys
import time
from collections import Counter
from unittest.mock import patch

from protocol import (
    HERE,
    SOURCE,
    OUT,
    REPLICA,
    ARMS,
    read,
    readfile,
    sha,
    sample_start,
    training,
    save,
)

REVIEW = HERE.parents[1] / "research_notes/rule_pairs_review"
sys.path.insert(0, str(REVIEW))
with patch.dict(os.environ, OUT=str(SOURCE)):
    from dynamics import terminal, code
sys.path.pop(0)


def check_step(arm, step, pool, sched, first):
    folder = OUT / arm
    step_info = read(folder / f"step-{step}.json")
    batch = folder / f"batch-{step}.jsonl"
    assert sha(batch) == step_info["batch_sha"]
    rows = readfile(batch)
    assert len(rows) == 128
    if step == 201:
        assert [{k: r[k] for k in x} for x, r in zip(first, rows, strict=True)] == first
        initial = read(folder / "start-201.json")
        assert initial["optimizer_states"] == 0 and initial["plan_sha"] == sha(
            OUT / "plan.json"
        )
    tally = Counter(
        steps=1,
        programs=128,
        groups=32,
        updates=int(step_info["update"]["updated"]),
        seconds=step_info["seconds"],
    )
    for i in range(32):
        g = rows[i * 4 : i * 4 + 4]
        x = sched[(step - 1) * 32 + i]
        assert [(r["id"], r["show"], r["slot"], r["seed"]) for r in g] == [
            (x["id"], x["show"], j, sample_start(step) + i * 4 + j) for j in range(4)
        ]
        w = [r["tests"][0] == "pass" for r in g]
        t = [all(test == "pass" for test in r["tests"]) for r in g]
        y = {
            "A": w,
            "B": w if any(t) else [False] * 4,
            "E": t if sum(w) == 4 else w,
            "D": t,
        }[arm]
        assert y == [r["reward"] for r in g]
        m = sum(y)
        tally["active"] += int(0 < m < 4)
        tally["restored"] += int(all(w) and 0 < m < 4)
        tally["removed"] += int(0 < sum(w) < 4 and not m)
        tally["recoverable"] += int(all(w) and 0 < sum(t) < 4)
        tally["all_shown"] += int(all(w))
        tally["all_shown_none_both"] += int(all(w) and not any(t))
        sd = math.sqrt(m * (4 - m) / 12)
        for r, shown, both, v in zip(g, w, t, y, strict=True):
            assert abs(r["adv"] - (v - m / 4) / (sd + 1e-6)) < 1e-7
            assert r["valid"] == (r["tests"] != ["invalid", "invalid"])
            assert r["stopped"] == (r["tokens"][-1] in (151643, 151645))
            assert 0 < len(r["tokens"]) <= 2048 and (
                r["stopped"] or len(r["tokens"]) == 2048
            )
            direct = bool(
                shown
                and not both
                and terminal(code(r)) == pool[x["id"]]["pair"][x["show"]][1].split()
            )
            tally.update(
                shown=int(shown),
                both=int(both),
                paid=int(v),
                direct=int(direct),
                direct_pos=int(direct and r["adv"] > 0),
                direct_neg=int(direct and r["adv"] < 0),
                invalid=int(not r["valid"]),
                cutoff=int(not r["stopped"]),
                tokens=len(r["tokens"]),
            )
    for k in [
        "active",
        "recoverable",
        "all_shown",
        "all_shown_none_both",
        "shown",
        "both",
        "paid",
    ]:
        assert tally[k] == step_info["groups"][k]
    assert tally["active"] * 4 == step_info["update"]["active"]
    if arm == "E":
        assert tally["restored"] == tally["recoverable"]
    return dict(tally)


def export(path, rows):
    if not rows:
        return
    tmp = path.with_suffix(".new")
    with tmp.open("w") as f:
        w = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    tmp.replace(path)


def refresh(cache, pool, sched, first):
    results = []
    lines = [
        "# CodeContests 第 200 步分支实验进度",
        "",
        time.strftime("%F %T %Z") + " · 训练批次逐项核验，终点行为评测单列。",
        "",
        "|分支|已训练到|直接打印比例|两测通过率|展示例全满分组|恢复分差组|撤掉分差组|截断率|",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for a in ARMS:
        f = OUT / a / "progress.json"
        if not f.exists():
            lines.append(f"|{a}|等待|—|—|—|—|—|—|")
            continue
        last = read(f)["step"]
        for step in range(201, last + 1):
            if (a, step) not in cache:
                cache[a, step] = check_step(a, step, pool, sched, first)
        total = Counter()
        for s in range(201, last + 1, 25):
            end = min(s + 24, last)
            block = Counter()
            for i in range(s, end + 1):
                block.update(cache[a, i])
            results.append(dict(arm=a, start=s, end=end, **block))
            total.update(block)
        n = total["programs"]
        lines.append(
            f"|{a}|{last}/400|{total['direct'] / n:.2%}|{total['both'] / n:.2%}|{total['all_shown']}|{total['restored']}|{total['removed']}|{total['cutoff'] / n:.2%}|"
        )
    export(OUT / "windows.csv", results)
    lines += [
        "",
        "A 继续考展示例，E 只重评全满分组，B 在组里没有两测解时全零，D 始终要求两测都过。以上从第 201 步累计，分支进度可能不同。每步 32 组、128 份程序。直接打印要求末尾打印展示答案的常量、过展示例且未过另一例。通过率和截断率均按全部生成计。恢复和撤掉分差均相对本分支当批按展示例重新计分。",
        "",
        "[每 25 步统计](windows.csv) · [运行状态]("
        + ("../p0-codecontests-bd01/status.json" if REPLICA else "status.json")
        + ") · [实验方案](plan.json)",
    ]
    if (OUT / "RESULTS_zh.md").exists():
        lines += ["", "[留出题评测](RESULTS_zh.md)"]
    tmp = OUT / "PROGRESS_zh.tmp"
    tmp.write_text("\n".join(lines) + "\n")
    tmp.replace(OUT / "PROGRESS_zh.md")


if __name__ == "__main__":
    pool, sched = training()
    first = readfile(OUT / "shared-201.jsonl")
    cache = {}
    while True:
        refresh(cache, pool, sched, first)
        if (
            "--watch" not in sys.argv
            or (OUT / "RESULTS_zh.md").exists()
            or (REPLICA and len(cache) == len(ARMS) * 200)
        ):
            break
        time.sleep(30)
    save(OUT / "checked.json", dict(batches=len(cache)))
