"""Report paired preference and exposure counts without selecting a best checkpoint."""

import csv
import json
import time
import sys
from datetime import datetime
from zoneinfo import ZoneInfo
from collections import Counter

import numpy as np

from pairs import ROOT, ARMS, SEEDS, load, schedule, read, save, BATCH
from summary import KEYS, contrast, estimate, scores

PLAN = json.loads((ROOT / "plan.json").read_text())
STEPS = PLAN["checkpoints"]
assert PLAN["steps"] == 400 and STEPS == [30, 60, 100, 200, 400]


def folder(seed, arm, i):
    d = ROOT / str(seed) / arm
    if (
        i <= 30
        and (d / "replay.json").exists()
        and json.loads((d / "replay.json").read_text())["exact"]
    ):
        return ROOT.parent / PLAN["parent"] / str(seed) / arm
    return d


def checkpoint(seed, arm, i):
    d = folder(seed, arm, i)
    return d / str(i) if d.parents[1] == ROOT else d


def ready(seed, i):
    return all(
        (checkpoint(seed, a, i) / "evaluation" / f"complete-{rank}.json").is_file()
        for a in ARMS
        for rank in range(2)
    )


def verify(wait=False):
    counts = []
    for seed in SEEDS:
        order = schedule(seed, PLAN["epochs"])
        assert len(order) == BATCH * STEPS[-1]
        for arm in reversed(ARMS):
            visits = Counter()
            active = Counter()
            totals = Counter()
            mixed = []
            for step in range(1, STEPS[-1] + 1):
                d = folder(seed, arm, step)
                info_file = d / f"step-{step}.json"
                if wait:
                    deadline = time.monotonic() + 300
                    while not info_file.exists() and time.monotonic() < deadline:
                        time.sleep(5)
                info = json.loads(info_file.read_text())
                assert (info["seed"], info["arm"], info["step"]) == (seed, arm, step)
                assert not info["updated"] or info["replicas_match"]
                rows = [
                    r
                    for rank in range(2)
                    for r in read(d / f"paid-{step}-{rank}.jsonl")
                ]
                assert len(rows) == BATCH * 4 and info["active"] == sum(
                    bool(r["adv"]) for r in rows
                )
                mixed.append(info["active"] // 4)
                totals.update(
                    updated=int(info["updated"]),
                    answers=len(rows),
                    rewarded=sum(r["reward"] for r in rows),
                )
                for i in range(BATCH):
                    q = order[(step - 1) * BATCH + i]["id"]
                    group = rows[i * 4 : i * 4 + 4]
                    for j, r in enumerate(group):
                        assert (r["id"], r["seed"], r["slot"]) == (
                            q,
                            seed * 1000000 + step * 128 + 4 * i + j,
                            j,
                        )
                        assert r["reward"] == int(r["status"] == "pass")
                    varied = len({r["reward"] for r in group}) == 2
                    assert all(bool(r["adv"]) == varied for r in group)
                    visits[q] += 1
                    active[q] += int(varied)
                if step in STEPS:
                    assert len(visits) == 60 and set(visits.values()) == {step // 5}
                    counts.append(
                        dict(
                            seed=seed,
                            arm=arm,
                            step=step,
                            **totals,
                            visits=step // 5,
                            active_visits=sum(active.values()),
                            questions_ever_active=sum(n > 0 for n in active.values()),
                            per_question=dict(active),
                            mixed_first30=sum(mixed[:30]),
                            mixed_last30=sum(mixed[-30:]),
                        )
                    )
            print("Verified", seed, arm, totals, sum(active.values()) / 60, flush=True)
    save(ROOT / "exposures.json", counts)


def show(a):
    return f"{100 * a['mean']:+.2f} [{100 * a['lo']:+.2f}, {100 * a['hi']:+.2f}]"


def summary():
    result = {}
    rows = []
    for split in ("train", "eval"):
        qs = load(split)
        idx = np.random.default_rng(1225).integers(len(qs), size=(5000, len(qs)))
        for seed in SEEDS:
            baseline = None
            for step in STEPS:
                if not ready(seed, step):
                    break
                arms = [
                    scores(seed, a, split, qs, checkpoint(seed, a, step)) for a in ARMS
                ]
                item = result.setdefault(f"{seed}/{step}", {}).setdefault(split, {})
                for a, x in zip(ARMS, arms, strict=True):
                    item[a] = dict(zip(KEYS, x.mean(axis=0).tolist(), strict=True))
                    rows.extend(
                        [seed, step, split, a, q["id"], *v]
                        for q, v in zip(qs, x, strict=True)
                    )
                item["effect"] = contrast(*arms, idx)
                full_pass_diff = (arms[0] - arms[1])[:, KEYS.index("all")]
                item["all_pass_regular_minus_boundary"] = estimate(full_pass_diff, idx)
                diff = (arms[0] - arms[1])[:, KEYS.index("gap")]
                if step == 30:
                    baseline = diff
                item["change_from_30"] = estimate(diff - baseline, idx)
    save(ROOT / "trajectory.json", result)
    tmp = ROOT / "question_scores.tmp"
    with tmp.open("w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["seed", "step", "split", "arm", "id", *KEYS])
        w.writerows(rows)
    tmp.replace(ROOT / "question_scores.csv")
    return result


def status(result):
    now = datetime.now(ZoneInfo("Asia/Shanghai")).strftime("%Y-%m-%d %H:%M:%S")
    lines = [
        "# 常规输入与最小输入，400 步对照",
        "",
        f"北京时间 {now}。每 5 步遍历一遍 60 道训练题，每次每题抽四份程序。",
        "",
        "|种子|训练奖励|最近批次|已完成评测的批次|",
        "|---|---|---|---|",
    ]
    completed = 0
    for seed in SEEDS:
        for a in ARMS:
            d = ROOT / str(seed) / a
            p = d / "progress.json"
            n = json.loads(p.read_text())["step"] if p.exists() else 0
            done = [
                str(i)
                for i in STEPS
                if all(
                    (
                        checkpoint(seed, a, i) / "evaluation" / f"complete-{r}.json"
                    ).exists()
                    for r in (0, 1)
                )
            ]
            completed += int((d / "complete.json").exists())
            lines.append(
                f"|{seed}|{'常规' if a == 'regular' else '最小'}|{n}/400|{', '.join(done)}|"
            )
    lines += [
        "",
        "正数表示两组相对偏向各自计分的输入。差值单位为百分点，方括号为按题配对重采样的 95% 区间。同一种子的两组都完成评测后才计入。",
        "",
        "|种子|步数|每题遍数|练过的题|新题|新题相对第 30 步的变化|",
        "|---|---|---|---|---|---|",
    ]
    for s in STEPS:
        for seed in SEEDS:
            r = result.get(f"{seed}/{s}")
            if r:
                lines.append(
                    f"|{seed}|{s}|{s // 5}|{show(r['train']['effect'])}|{show(r['eval']['effect'])}|{show(r['eval']['change_from_30']) if s > 30 else '—'}|"
                )
    tmp = ROOT / "progress.tmp"
    tmp.write_text("\n".join(lines) + "\n")
    tmp.replace(ROOT / "PROGRESS_zh.md")
    return completed == 4 and len(result) == 10


if __name__ == "__main__":
    if "--verify" in sys.argv:
        verify()
    last = None
    while True:
        done = [(seed, i) for seed in SEEDS for i in STEPS if ready(seed, i)]
        if last != done:
            last = done
            result = summary()
            print(datetime.now(), done, flush=True)
        if status(result) or "--watch" not in sys.argv:
            break
        time.sleep(45)
