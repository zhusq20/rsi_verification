"""Watch training commits and summarize only complete, fresh post-training draws."""

import json
import sys
import time
from collections import defaultdict
from datetime import datetime
from statistics import mean
from zoneinfo import ZoneInfo

from design import ROOT, SEEDS, SIGMA, assignment, dump, questions
from after import running


def read_json(path):
    return json.loads(path.read_text())


def measures(mask, paid):
    s, h = mask[paid] == "1", mask[1 - paid] == "1"
    cfail = mask[8:] != "11"
    return dict(
        R=(s - h) * cfail,
        M=int(s and cfail),
        shared=int(s and h and cfail),
        preference=s - h,
        strict=int(mask == "1" * 10),
        invalid=int("I" in mask),
        run_fail=int("E" in mask or "T" in mask),
        timeout=int("T" in mask),
        complete=int(set(mask) <= set("01")),
    )


def summarize(folder, seed):
    target = folder / "evaluation"
    if (target / "by_question.json").exists():
        return
    alloc = assignment(seed)
    by = {}
    for split in ("train", "eval"):
        data = questions(split)
        seen = defaultdict(list)
        for f in target.glob(f"{split}-*.jsonl"):
            for line in f.read_text().splitlines():
                r = json.loads(line)
                seen[r["id"]].append(r)
        assert set(seen) == set(data)
        for i, (key, q) in enumerate(data.items()):
            rows = seen[key]
            offset = 10000 if split == "train" else 0
            assert [r["seed"] for r in rows] == [
                seed * 1000000 + 500000 + offset + i * 16 + j for j in range(16)
            ]
            stats = [measures(r["mask"], alloc["paid"][key]) for r in rows]
            item = {k: mean(x[k] for x in stats) for k in stats[0]}
            by[key] = dict(split=split, selected=key in alloc["switch"], **item)
    dump(target / "by_question.json", by)


def paired(folder, base):
    data = read_json(folder / "evaluation" / "by_question.json")
    result = {}
    groups = defaultdict(list)
    for q, r in data.items():
        level = (
            "zero"
            if base[q]["strict"] == 0
            else "low"
            if base[q]["strict"] < 0.5
            else "high"
        )
        groups[r["split"]].append(q)
        groups[r["split"] + "_" + level].append(q)
        if r["split"] == "train":
            groups["selected" if r["selected"] else "other"].append(q)
    for name, ids in groups.items():
        stats = {}
        for key in data[ids[0]]:
            if key in ("split", "selected"):
                continue
            stats[key] = mean(data[q][key] for q in ids)
            stats[key + "_vs_base"] = mean(data[q][key] - base[q][key] for q in ids)
        result[name] = dict(n=len(ids), **stats)
    return result


def costs(folder):
    steps = [read_json(f) for f in folder.glob("step-*.json")]
    p1 = folder.parent.name == "p1"
    info = dict(
        training_gpu_hours=sum(s["seconds"] for s in steps) * (1 if p1 else 2) / 3600
    )
    if p1:
        ratios = [
            s["update_norm"] * s["batch"] / (SIGMA * s["rank"] ** 0.5) for s in steps
        ]
        info["mean_update_over_noise_rms"] = mean(ratios)
    return info


def render():
    now = datetime.now(ZoneInfo("Asia/Shanghai")).strftime("%Y-%m-%d %H:%M:%S")
    paused = (ROOT / "P1_PAUSED.json").exists()
    target = 8 if paused else 62
    active = []
    p1done = p2done = 0
    summary = {}
    for seed in SEEDS:
        root = ROOT / str(seed)
        for folder in [
            *sorted(root.glob("p1/*")),
            *[root / "p2" / a for a in ("trunk", "stay", "switch")],
        ]:
            if not folder.exists():
                continue
            p1 = folder.parent.name == "p1"
            if (folder / "complete.json").exists():
                p1done += int(p1)
                p2done += int(not p1)
                if not (folder / "cost.json").exists():
                    dump(folder / "cost.json", costs(folder))
                continue
            if p1 and not (folder / "worker.json").exists():
                continue
            gpu = (
                read_json(folder / "worker.json")["gpu"]
                if p1
                else ("4–5" if seed == 42 else "6–7")
            )
            if folder.name == "switch" and (ROOT / f"switch-{seed}.pid").exists():
                gpu = "0–1" if seed == 42 else "2–3"
            path = folder / "progress.json"
            if path.exists():
                info = read_json(path)
                step = (
                    info["step"] if p1 or folder.name == "trunk" else info["step"] - 400
                )
                progress = f"{step}/{info.get('steps', 400)}"
                last = f"{info['seconds']:.1f}"
                delta = (
                    f"{info['max_spent']:.4f}"
                    if info.get("max_spent") is not None
                    else "—"
                )
            else:
                progress, last, delta = "首步中", "—", "—"
            active.append(
                f"| {gpu} | {seed} | {folder.name} | {progress} | {last} | {delta} |"
            )
        base = root / "base" / "evaluation" / "by_question.json"
        folders = [root / "base", *root.glob("p2/*" if paused else "p*/*")]
        for f in folders:
            if (f / "evaluation" / "complete.json").exists():
                summarize(f, seed)
        if base.exists():
            baseline = read_json(base)
            for f in folders:
                if not (f / "evaluation" / "by_question.json").exists():
                    continue
                cache = f / "evaluation" / "metrics.json"
                if not cache.exists():
                    dump(cache, paired(f, baseline))
                summary[str(f.relative_to(ROOT))] = read_json(cache)
    done = len(summary)
    lines = [
        "# P1 和 P2 实验进度",
        "",
        f"北京时间 {now} 更新。P1 完成 {p1done}/54 组。P2 完成 {p2done}/6 段。冻结评测完成 {done}/{target} 个检查点。",
        "",
        "| GPU | 种子 | 当前实验 | 本段步数 | 最近一步秒数 | 单题最大累计影响 |",
        "|---|---|---|---|---|---|",
        *sorted(active),
        "",
        "P1 每组生成 8192 份程序。P2 每个种子先跑 400 步，再从同一状态分别续训 400 步。评测在训练进程释放显卡后自动接续。",
        "",
    ]
    if paused:
        lines[4:4] = [
            "P1 暂停领取新组，已领取的组跑完保存。当前仅评测两个种子的起点和 P2 检查点。",
            "",
        ]
    if summary:
        lines += [
            "| 检查点 | 训练题 R | 训练题 M | 共同误奖 | 新题十测全过 | 新题运行失败 |",
            "|---|---|---|---|---|---|",
        ]
        for name, item in sorted(summary.items()):
            t, e = item["train"], item["eval"]
            lines.append(
                f"| {name} | {t['R']:.2%} | {t['M']:.2%} | {t['shared']:.2%} | {e['strict']:.2%} | {e['run_fail']:.2%} |"
            )
        for seed in SEEDS:
            stay = summary.get(f"{seed}/p2/stay")
            switch = summary.get(f"{seed}/p2/switch")
            if stay and switch:
                d = [
                    100 * (switch[k]["R"] - stay[k]["R"]) for k in ("selected", "other")
                ]
                lines += [
                    "",
                    f"种子 {seed} 换测分支相对保持分支的 R 变化，抽中题为 {d[0]:+.2f} 个百分点，其余题为 {d[1]:+.2f} 个百分点，差中差为 {d[0] - d[1]:+.2f} 个百分点。",
                ]
        dump(ROOT / "metrics.json", summary)
    for pidfile in ROOT.glob("*.pid"):
        if pidfile.stem == "monitor" or running(int(pidfile.read_text())):
            continue
        if paused and pidfile.stem.startswith(("p2-", "switch-")):
            arm = "stay" if pidfile.stem.startswith("p2-") else "switch"
            if (
                ROOT / pidfile.stem.split("-")[1] / "p2" / arm / "complete.json"
            ).exists():
                continue
        log = pidfile.with_suffix(".log")
        text = log.read_text()
        if "QUEUE DRAINED" not in text and not (
            pidfile.stem.startswith("p2-")
            and (ROOT / pidfile.stem[3:] / "p2" / "switch" / "complete.json").exists()
        ):
            lines += ["", f"进程已退出且未见完成记录，请检查 {log.name}。"]
    tmp = ROOT / "progress.tmp"
    tmp.write_text("\n".join(lines) + "\n")
    tmp.replace(ROOT / "PROGRESS_zh.md")
    return done == target


if __name__ == "__main__":
    while not render() and "--watch" in sys.argv:
        if not any(
            running(int(p.read_text()))
            for p in ROOT.glob("*.pid")
            if p.stem != "monitor"
        ):
            break
        time.sleep(45)
