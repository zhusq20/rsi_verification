"""Run from the rsi_verification root with the local frozen P2 evaluation files."""

import csv
import json
import random
import statistics
from pathlib import Path

OUT = Path("runs/full_rl/verification-depth-01/replay")
OUT.mkdir(parents=True, exist_ok=True)
ROOT = Path("runs/full_rl/feedback-01")
N = 64
DEPTH = (1, 2, 4, 8)


def read_groups(seed, arm):
    path = ROOT / str(seed) / arm / "evaluation"
    records = {}
    for f in sorted(path.glob("train-*.jsonl")):
        for line in f.read_text().splitlines():
            r = json.loads(line)
            rec = records.setdefault(r["id"], [])
            assert r["slot"] == len(rec) and len(r["mask"]) == 10
            rec.append(r["mask"])
    assert len(records) == 512 and all(len(x) == 16 for x in records.values())
    return [a[i : i + 4] for _, a in sorted(records.items()) for i in range(0, 16, 4)]


def run(seed, arm):
    groups = read_groups(seed, arm)
    rng, extra = random.Random(42200 + seed), random.Random(2100 + seed)
    totals = {(k, b): [0] * 5 for k in DEPTH for b in ("128", "all")}
    for _ in range(N):
        for offset in range(4):
            epoch = groups[offset::4]
            rng.shuffle(epoch)
            for start in range(0, 512, 32):
                batch = epoch[start : start + 32]
                order = [rng.sample(range(4), 4) for _ in batch]
                pre = [rng.sample(range(8), 2) for _ in batch]
                priority = rng.sample(range(32), 32)
                tests = [
                    t + extra.sample(sorted(set(range(8)) - set(t)), 6) for t in pre
                ]
                for k in DEPTH:
                    cost = 0
                    for g in priority:
                        pos = None
                        negative = False
                        for a in order[g]:
                            mask = batch[g][a]
                            for j in tests[g][:k]:
                                cost += 1
                                if mask[j] != "1":
                                    negative = True
                                    break
                            else:
                                if pos is None:
                                    pos = mask
                            if pos is not None and negative:
                                for b in ("128", "all"):
                                    if b == "128" and cost > 128:
                                        continue
                                    row = totals[k, b]
                                    row[1] += 1
                                    row[2] += pos == "1" * 10
                                    row[3] += pos[8:] == "11"
                                    row[4] += "0" in pos[8:]
                                break
                    totals[k, "all"][0] += cost
                    totals[k, "128"][0] += min(cost, 128)
    for (k, b), t in totals.items():
        yield dict(
            checkpoint=arm,
            seed=seed,
            depth=k,
            budget=b,
            **dict(
                zip(
                    ("queries", "pairs", "pass10", "pass_audit", "wrong_audit"),
                    [v / N for v in t],
                )
            ),
        )


def save(name, rows):
    with (OUT / name).open("w", newline="") as fp:
        w = csv.DictWriter(fp, fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    raw = [
        r
        for arm in ("p2/stay", "base", "p2/trunk", "p2/switch")
        for seed in (42, 137)
        for r in run(seed, arm)
    ]
    save("by_seed.csv", raw)
    avg = []
    for arm in dict.fromkeys(r["checkpoint"] for r in raw):
        for b in ("128", "all"):
            for k in DEPTH:
                rows = [
                    r
                    for r in raw
                    if (r["checkpoint"], r["budget"], r["depth"]) == (arm, b, k)
                ]
                t = {
                    key: statistics.mean(r[key] for r in rows)
                    for key in (
                        "queries",
                        "pairs",
                        "pass10",
                        "pass_audit",
                        "wrong_audit",
                    )
                }
                avg.append(
                    dict(
                        checkpoint=arm,
                        depth=k,
                        budget=b,
                        **t,
                        audit_rate=100 * t["pass_audit"] / t["pairs"],
                        strict_rate=100 * t["pass10"] / t["pairs"],
                    )
                )
    save("summary.csv", avg)
