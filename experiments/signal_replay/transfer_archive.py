"""A second programming corpus. No displayed examples and no retraining."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import math
import random
from statistics import mean

import numpy as np

from diagnostics import RESULTS, table, write_csv
from freeze import HERE, RUNS
from selection import read, save, sha

DESIGN = HERE / "protocol/TRANSFER_ARCHIVE_zh.md"
DEST = RESULTS / "codeforces"
SEEDS = (42, 142, 242)
POLICIES = "AEFC"
HISTORY = range(129, 256)
REQUESTS = range(257, 384)
ROOT = {s: RUNS / ("tied-01" if s == 42 else f"tied-01-s{s}") for s in SEEDS}


def orders(ids, seed):
    out = []
    assert len(ids) == len(set(ids)) == 383
    for epoch in range(12):
        rng = random.Random(seed + epoch)
        n = len(out) % 12
        while True:
            visit = rng.sample(ids, len(ids))
            if not n or not set(visit[: 12 - n]) & set(out[-n:]):
                break
        out.extend(visit)
    return {j + 1: out[12 * j : 12 * (j + 1)] for j in range(383)}


def grade(scores, arm):
    weak = [s[1] == "P" for s in scores]
    strong = [s == "PPPP" for s in scores]
    active = arm == "C" or (arm == "E" and all(weak)) or (arm == "F" and not all(weak))
    reward = strong if any(strong) and active else weak
    mu = sum(reward) / 4
    sd = math.sqrt(sum((x - mu) ** 2 for x in reward) / 3)
    return weak, strong, [(int(x), (x - mu) / (sd + 1e-6)) for x in reward]


def parse(seed, arm, step, ids):
    path = ROOT[seed] / arm
    raw = (path / f"batch-{step}.jsonl").read_bytes()
    log = (path / f"audit-{step}.json").read_bytes()
    meta = (path / f"step-{step}.json").read_bytes()
    notes = json.loads(meta)
    assert notes["step"] == step and notes["arm"] == arm
    batch = [json.loads(x) for x in raw.splitlines()]
    obs = json.loads(log)
    assert len(batch) == len(obs["scores"]) == 48 and obs["step"] == step
    groups = []
    changes = 0
    counts = Counter()
    for j, k in enumerate(ids):
        group = batch[4 * j : 4 * j + 4]
        initial = [r["scores"] for r in group]
        later = obs["scores"][4 * j : 4 * j + 4]
        w, b, rewards = grade(initial, arm)
        counts.update(
            weak=sum(w),
            strong=sum(b),
            paid=sum(r[0] for r in rewards),
            active=int(len(set(rewards)) > 1),
            without=int(w != b and not any(b) and not all(w)),
            **{"with": int(w != b and any(b))},
            tied=int(w != b and any(b) and all(w)),
        )
        for idx, r in enumerate(group):
            assert (r["id"], r["slot"]) == (k, idx)
            assert r["seed"] == seed * 1000000 + step * 128 + 4 * j + idx
            assert len(initial[idx]) == 4 and len(later[idx]) == 8
            assert set(initial[idx] + later[idx]) <= set("PWIRT")
            assert (r["reward"], r["adv"]) == rewards[idx]
            changes += int(
                [x == "P" for x in initial[idx]] != [x == "P" for x in later[idx][:4]]
            )
        groups.append(
            dict(
                seed=seed,
                arm=arm,
                step=step,
                id=k,
                scores=" ".join(initial),
                audit=" ".join(later),
                n_weak=sum(w),
                n_strong=sum(b),
            )
        )
    assert changes == obs["changed"]
    assert counts == notes["groups"], (seed, arm, step, counts, notes["groups"])
    hashes = {
        name: hashlib.sha256(x).hexdigest()
        for name, x in zip(("raw", "audit", "step"), (raw, log, meta), strict=True)
    }
    return groups, dict(changed=changes, **hashes)


def prepare():
    dataset = None
    for seed in SEEDS:
        path = ROOT[seed]
        plan = read(path / "plan.json")
        assert plan["seed"] == seed and plan["epochs"] == 12 and plan["steps"] == 383
        assert read(path / "complete.json")["checked"]
        hashes = {t: sha(path / (t + ".json")) for t in ("train", "audit")}
        assert all(plan["sha"][k] == h for k, h in hashes.items())
        if dataset is None:
            dataset = hashes
        assert dataset == hashes
        tasks = read(path / "train.json")
        audit = read(path / "audit.json")
        for q, t in zip(tasks, audit, strict=True):
            assert (
                q["id"] == t["id"]
                and q["tests"] == t["tests"][:4]
                and len(t["tests"]) == 8
            )
            assert (
                not q["examples"] and not t["examples"] and q["prompt"] == t["prompt"]
            )
        order = orders([r["id"] for r in tasks], seed)
        for a in POLICIES:
            file = DEST / f"groups-{seed}-{a}.csv"
            if file.is_file() and file.with_suffix(".json").is_file():
                if read(file.with_suffix(".json"))["groups"] == sha(file):
                    continue
            rows = []
            manifests = {}
            with ThreadPoolExecutor(5) as ex:
                queue = {
                    t: ex.submit(parse, seed, a, t, order[t])
                    for t in [*HISTORY, *REQUESTS]
                }
                for t, f in queue.items():
                    g, h = f.result()
                    rows.extend(g)
                    manifests[str(t)] = h
            write_csv(file, rows, freeze=True)
            save(
                file.with_suffix(".json"),
                dict(
                    plan=sha(DESIGN),
                    data=dataset,
                    source=sha(path / "plan.json"),
                    groups=sha(file),
                    logs=manifests,
                ),
                freeze=True,
            )
            print(
                seed,
                a,
                len(rows),
                "groups",
                sum(r["changed"] for r in manifests.values()),
                "changed",
                flush=True,
            )


def exposure(count, matched, quota):
    assert 0 <= matched <= count and 0 < quota <= count
    hit = min(1.0, quota / matched) if matched else 0
    fallback = max(0, quota - matched) / (count - matched) if matched < count else 0
    assert math.isclose(hit * matched + fallback * (count - matched), quota)
    return hit, fallback


def select(seed, arm):
    p = DEST / f"groups-{seed}-{arm}.csv"
    info = read(p.with_suffix(".json"))
    assert sha(DESIGN) == info["plan"] and sha(p) == info["groups"]
    history = defaultdict(list)
    archive_visits = Counter()
    future = defaultdict(list)
    for r in table(p):
        k, step = r["id"], int(r["step"])
        paid, audit = r["scores"].split(), r["audit"].split()
        assert len(paid) == len(audit) == 4
        if step in HISTORY:
            archive_visits[k] += 1
            for j, (before, after) in enumerate(zip(paid, audit, strict=True)):
                if before == "PPPP":
                    history[k].append(
                        dict(
                            step=step,
                            slot=j,
                            passes=int(after[4:] == "PPPP"),
                            all_again=int(after == "P" * 8),
                        )
                    )
        else:
            assert step in REQUESTS
            future[step].append((k, int(r["n_weak"]), int(r["n_strong"])))
    assert len(archive_visits) == 383 and sum(archive_visits.values()) == 1524
    assert len(future) == 127 and all(len(x) == 12 for x in future.values())
    assert min(archive_visits.values()) >= 2 and max(archive_visits.values()) == 4
    assert len(set(k for series in future.values() for k, _, _ in series)) == 383
    for label, cap in (("full", 2), ("full", 1), ("broad", 2)):
        visits = Counter()
        weights = Counter()
        priority = 0
        for step in REQUESTS:
            requests = {
                k for k, w, b in future[step] if b == 0 and (label == "broad" or w == 4)
            }
            visits.update(requests)
            found = requests & history.keys()
            priority += min(cap, len(found))
            yes, no = exposure(len(history), len(found), cap)
            weights.update({k: yes if k in found else no for k in history})
        base = dict(seed=seed, arm=arm, request=label, cap=cap)
        records = []
        for k, n in archive_visits.items():
            bank = history.get(k, [])
            first = bank[0] if bank else dict(step="", slot="", passes=0, all_again=0)
            records.append(
                dict(
                    **base,
                    id=k,
                    visits=n,
                    history=len(bank),
                    archived=int(bool(bank)),
                    **first,
                    any_pass=int(any(r["passes"] for r in bank)),
                    requests=visits[k],
                    weight=weights[k],
                )
            )
        slots = cap * len(future)
        assert math.isclose(sum(weights.values()), slots)
        passes = sum(r["passes"] for r in records)
        covered = sum(visits[k] for k in history)
        earliest = sum(r["passes"] * r["requests"] for r in records)
        best = sum(r["any_pass"] * r["requests"] for r in records)
        summary = dict(
            **base,
            bank=len(history),
            passes=passes,
            requested=sum(visits.values()),
            covered=covered,
            earliest=earliest,
            any_pass=best,
            slots=slots,
            priority=priority,
        )
        for col, tag in [("passes", ""), ("all_again", "_recheck")]:
            uniform = sum(r[col] for r in records) / len(history)
            expected = sum(r["weight"] * r[col] for r in records) / slots
            summary.update(
                {
                    f"uniform{tag}": uniform * 100,
                    f"expected{tag}": expected * 100,
                    f"gap{tag}": (expected - uniform) * 100,
                }
            )
        yield base, records, summary


def summarize():
    data, items = [], []
    by = defaultdict(dict)
    for seed in SEEDS:
        for arm in POLICIES:
            for base, group, stats in select(seed, arm):
                items.extend(group)
                data.append(stats)
                by[arm, base["request"], base["cap"]][seed] = group
                if base["request"] == "full" and base["cap"] == 2:
                    print(
                        seed,
                        arm,
                        *(
                            stats[k]
                            for k in (
                                "bank",
                                "passes",
                                "requested",
                                "covered",
                                "earliest",
                                "any_pass",
                                "priority",
                            )
                        ),
                        *(round(stats[k], 2) for k in ("uniform", "expected", "gap")),
                        flush=True,
                    )
    write_csv(DEST / "items.csv", items, freeze=True)
    write_csv(DEST / "trajectories.csv", data, freeze=True)
    results = []
    for (a, label, cap), groups in by.items():
        denom = 383
        profiles = []
        for s in SEEDS:
            rows = sorted(groups[s], key=lambda r: r["id"])
            profiles.append(
                [
                    [r["archived"], r["weight"], r["passes"], r["weight"] * r["passes"]]
                    for r in rows
                ]
            )
        x = np.array(profiles, float)
        assert x.shape == (3, denom, 4)
        x = x.transpose((1, 0, 2)).reshape(denom, 12)

        def h(y):
            vals = y.reshape((-1, 3, 4))
            u = (vals[:, :, 2] / vals[:, :, 0]).mean(axis=1)
            t = (vals[:, :, 3] / vals[:, :, 1]).mean(axis=1)
            return np.stack((u, t, t - u), axis=1) * 100

        center = h(x.sum(axis=0))[0]
        rng = np.random.default_rng(42200)
        samples = []
        for _ in range(40):
            ix = rng.integers(denom, size=(500, denom))
            counts = np.bincount(
                (ix + denom * np.arange(500)[:, None]).ravel(), minlength=denom * 500
            ).reshape(500, denom)
            samples.append(h(counts @ x))
        lo, hi = np.percentile(np.concatenate(samples, axis=0), [2.5, 97.5], axis=0)
        related = [
            r
            for r in data
            if r["arm"] == a and r["request"] == label and r["cap"] == cap
        ]
        for j, m in enumerate(("uniform", "expected", "gap")):
            assert math.isclose(center[j], mean(r[m] for r in related))
            results.append(
                dict(
                    arm=a,
                    request=label,
                    cap=cap,
                    metric=m,
                    mean=center[j],
                    lo=lo[j],
                    hi=hi[j],
                )
            )
    write_csv(DEST / "summary.csv", results, freeze=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("action", choices=("prepare", "report", "both"))
    a = p.parse_args()
    if a.action != "report":
        prepare()
    if a.action != "prepare":
        summarize()
