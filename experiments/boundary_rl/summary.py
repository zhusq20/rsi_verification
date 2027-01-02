"""Question-paired estimates for the frozen lower-bound pilot. CPU only."""

import csv
import json
from collections import Counter, defaultdict

import numpy as np

from pairs import ROOT, SEEDS, ARMS, DRAWS, BATCH, load, read, schedule, save

KEYS = (
    "regular",
    "boundary",
    "both",
    "all",
    "only_regular",
    "only_boundary",
    "gap",
    "execution_failure",
)
VALID = {"pass", "wrong", "invalid", "runtime", "timeout"}


def measures(status):
    assert len(status) >= 2 and set(status) <= VALID
    a, b = [int(x == "pass") for x in status[:2]]
    return [
        a,
        b,
        a * b,
        int(all(x == "pass" for x in status)),
        a * (1 - b),
        b * (1 - a),
        a - b,
        int(any(x not in {"pass", "wrong"} for x in status[:2])),
    ]


def verify_training(seed):
    order = schedule(seed)
    plan = json.loads((ROOT / "plan.json").read_text())
    assert len(order) == len(load("train")) * plan["epochs"]
    steps = len(order) // BATCH
    summary = {}
    first = {}
    for arm in ARMS:
        root = ROOT / str(seed) / arm
        assert json.loads((root / "trained.json").read_text())["step"] == steps
        counts = Counter()
        for i in range(1, steps + 1):
            s = json.loads((root / f"step-{i}.json").read_text())
            assert s["step"] == i and s["seed"] == seed and s["arm"] == arm
            assert not s["updated"] or s["replicas_match"]
            rows = [
                r for rank in range(2) for r in read(root / f"paid-{i}-{rank}.jsonl")
            ]
            if i == 1:
                first[arm] = rows
            assert (
                len(rows) == 4 * BATCH
                and sum(r["adv"] != 0 for r in rows) == s["active"]
            )
            for j, r in enumerate(rows):
                q = order[(i - 1) * BATCH + j // 4]
                assert (r["id"], r["slot"], r["seed"]) == (
                    q["id"],
                    j % 4,
                    seed * 1000000 + i * 128 + j,
                )
                assert r["status"] in VALID and r["reward"] == int(
                    r["status"] == "pass"
                )
            counts.update(
                steps=1,
                updated=int(s["updated"]),
                active=s["active"],
                generated=len(rows),
                rewarded=sum(r["reward"] for r in rows),
            )
        summary[arm] = dict(counts)
    diff = unmatched = 0
    for x, y in zip(first["regular"], first["boundary"], strict=True):
        if x["tokens"] != y["tokens"]:
            # Concurrent sampling may diverge even with matched seeds. Only
            # compare the two rewards when the sampled program is identical.
            assert plan.get("source") == "open-r1/codeforces"
            unmatched += 1
            continue
        diff += int(x["reward"] != y["reward"])
    if plan.get("source") == "open-r1/codeforces":
        summary["first_step_different_generations"] = unmatched
        summary["first_step_matched_generations"] = 4 * BATCH - unmatched
    summary["first_step_reward_changes"] = diff
    return summary


def scores(seed, arm, split, qs, checkpoint=None):
    folder = (checkpoint or ROOT / str(seed) / arm) / "evaluation"
    k = DRAWS[split]
    seen = defaultdict(list)
    for rank in range(2):
        done = json.loads((folder / f"complete-{rank}.json").read_text())
        assert done["count"] == sum(
            len(load(key)[rank::2]) * n for key, n in DRAWS.items()
        )
        part = qs[rank::2]
        off = seed * 1000000 + 600000 + rank * 10000 + (5000 if split == "train" else 0)
        for i in range(0, len(part), 16):
            rows = read(folder / f"{split}-{rank}-{i}.jsonl")
            assert len(rows) == k * len(part[i : i + 16])
            for j, r in enumerate(rows):
                q = part[i + j // k]
                assert (r["id"], r["slot"], r["seed"]) == (
                    q["id"],
                    j % k,
                    off + i * k + j,
                )
                assert len(r["statuses"]) == len(q["tests"])
                seen[q["id"]].append(measures(r["statuses"]))
    assert len(seen) == len(qs) and all(len(v) == k for v in seen.values())
    return np.array([seen[q["id"]] for q in qs]).mean(axis=1)


def estimate(x, idx):
    lo, hi = np.quantile(x[idx].mean(axis=1), [0.025, 0.975])
    return dict(mean=float(x.mean()), lo=float(lo), hi=float(hi))


def contrast(x, y, idx):
    gap = KEYS.index("gap")
    assert np.allclose((x - y)[:, gap], (x - y)[:, 0] - (x - y)[:, 1])
    assert np.allclose((x - y)[:, gap], (x - y)[:, 4] - (x - y)[:, 5])
    return estimate((x - y)[:, gap], idx)


def main():
    result = {}
    rows = []
    for seed in SEEDS:
        summary = result[seed] = {"training": verify_training(seed)}
        for split in ("eval", "train"):
            qs = load(split)
            idx = np.random.default_rng(1225).integers(len(qs), size=(5000, len(qs)))
            arms = [scores(seed, arm, split, qs) for arm in ARMS]
            data = summary[split] = {}
            for name, x in zip(ARMS, arms, strict=True):
                data[name] = dict(zip(KEYS, x.mean(axis=0).tolist(), strict=True))
                rows.extend(
                    [seed, split, name, q["id"], *v] for q, v in zip(qs, x, strict=True)
                )
            data["effect"] = contrast(*arms, idx)
            print(seed, split, data)
    save(ROOT / "results.json", result)
    with (ROOT / "questions.csv").open("w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["seed", "split", "arm", "id", *KEYS])
        w.writerows(rows)


if __name__ == "__main__":
    main()
