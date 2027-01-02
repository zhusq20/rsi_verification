"""Independently reconstruct each replay permutation, reward, advantage and budget."""

import argparse
import math
import random
from collections import Counter

from diagnostics import RESULTS, labels, write_csv
from freeze import OUT, PLAN, SEED, batch, load
from monitor import code, terminal
from selection import (
    ARMS,
    BOTH,
    FIRST,
    LAST,
    QUOTA,
    groups,
    key,
    read,
    records,
    save,
    sha,
    validate,
)


def verify_step(arm, s, pool, schedule, bank):
    info = read(OUT / arm / f"step-{s}.json")
    path = OUT / arm / f"batch-{s}.jsonl"
    assert info["arm"] == arm and info["step"] == s and info["batch_sha"] == sha(path)
    rows = records(path)
    validate(rows, batch(schedule, s), SEED, s)
    if s == FIRST:
        assert sha(OUT / "shared-301.jsonl") == sha(path)
        start = read(OUT / arm / f"start-{FIRST}.json")
        assert (
            start["step"] == FIRST - 1
            and start["optimizer_states"] == 0
            and start["plan_sha"] == sha(PLAN)
        )
    counts = Counter()
    covered = set()
    direct = 0
    for k, g in groups(rows):
        w = [int(r["tests"][0] == "pass") for r in g]
        y = [int(r["tests"] == BOTH) for r in g]
        m = sum(y) / 4
        sd = math.sqrt(sum((v - m) ** 2 for v in y) / 3)
        mixed = 0 < sum(y) < 4
        target = all(w) and not any(y)
        counts.update(
            shown=sum(w),
            both=sum(y),
            active=int(mixed),
            all_zero=int(not any(y)),
            all_shown=int(all(w)),
            recoverable=int(all(w) and mixed),
            stalled=int(target),
            all_both=int(all(y)),
        )
        if target and k in bank:
            covered.add(k)
        for r, v, shown in zip(g, y, w, strict=True):
            assert (
                r["size"] == 4
                and r["reward"] == v
                and abs(r["adv"] - (v - m) / (sd + 1e-6)) < 1e-10
            )
            assert r["valid"] == ("invalid" not in r["tests"])
            if shown and not v:
                direct += int(terminal(code(r)) == pool[k[0]]["pair"][k[1]][1].split())
    assert dict(counts) == info["groups"]
    order = sorted(bank)
    random.Random(f"replay-v1/{SEED}/{s}").shuffle(order)
    if arm == "T":
        order = [k for k in order if k in covered] + [
            k for k in order if k not in covered
        ]
    expected = order[:QUOTA] if arm != "S" else []
    replay = info["replay"]
    given = replay["selected"]
    assert expected == list(map(key, given)) and len(set(expected)) == len(given)
    assert replay["triggered"] == counts["stalled"] and replay["covered"] == len(
        covered
    )
    for item, k in zip(given, expected, strict=True):
        r = bank[k]
        assert (
            201 <= item["source_step"] == r["step"] <= 300 and item["slot"] == r["slot"]
        )
        assert item["tokens"] == len(r["tokens"]) and item["hit"] == (k in covered)
    assert replay["tokens"] == sum(x["tokens"] for x in given)
    assert replay["hits"] == sum(x["hit"] for x in given)
    assert replay["fallback"] == (max(0, QUOTA - len(covered)) if arm == "T" else 0)
    check = info["update"]
    assert check["active"] == 4 * counts["active"]
    assert check["updated"] == bool(given or counts["active"])
    assert len(check["replay_nll"]) == len(given)
    assert all(
        math.isfinite(x) and x >= 0 for x in [check["norm"], *check["replay_nll"]]
    )
    assert sum(not r["valid"] for r in rows) == info["invalid"]
    assert sum(not r["stopped"] for r in rows) == info["truncated"]
    assert sum(len(r["tokens"]) for r in rows) == info["tokens"]
    return dict(
        model=arm,
        step=s,
        **counts,
        direct=direct,
        covered=len(covered),
        slots=len(given),
        hits=replay["hits"],
        fallback=replay["fallback"],
        generated=info["tokens"],
        replayed=replay["tokens"],
        invalid=info["invalid"],
        cutoff=info["truncated"],
        updated=int(check["updated"]),
        grad_norm=check["norm"],
        clipped=int(check["norm"] > 1),
        nll_sum=sum(check["replay_nll"]),
        seconds=info["seconds"],
        sampling_grading=info["generate_grade"],
    ), given


def inspect(arms, complete):
    _, pool, schedule, bank = load()
    rows, chosen, totals = [], [], []
    for arm in arms:
        if complete:
            assert read(OUT / arm / "complete.json")["step"] == LAST
            assert read(OUT / arm / f"verified-{LAST}.json")["meta"] == sha(
                OUT / arm / f"model-{LAST}.json"
            )
            assert (
                sha(OUT / arm / f"model-{LAST}.zst")
                == read(OUT / arm / f"model-{LAST}.json")["packed"]
            )
        path = OUT / arm / "progress.json"
        if not path.exists():
            continue
        end = read(path)["step"]
        if complete:
            assert end == LAST
        total = Counter()
        for s in range(FIRST, end + 1):
            line, items = verify_step(arm, s, pool, schedule, bank)
            rows.append(line)
            chosen.extend(dict(model=arm, step=s, **x) for x in items)
            total.update({k: v for k, v in line.items() if k not in ("model", "step")})
        totals.append(dict(model=arm, steps=end - FIRST + 1, **total))
    quality = labels()
    for z in chosen:
        q = quality[key(z)]
        z.update(strict=q["strict"], hidden=q["hidden"])
    for t in totals:
        subset = [z for z in chosen if z["model"] == t["model"]]
        t.update(
            unique_prompts=len({key(z) for z in subset}),
            unique_tasks=len({z["id"] for z in subset}),
            replay_all=sum(z["strict"] for z in subset),
            replay_hidden=sum(z["hidden"] for z in subset),
            target_all=sum(z["strict"] and z["hit"] for z in subset),
        )
        t["mean_grad_norm"] = t.pop("grad_norm") / t["steps"]
        t["mean_replay_nll"] = t["nll_sum"] / len(subset) if subset else ""
        t.pop("nll_sum")
        print(t, flush=True)
    if not rows:
        return
    folder = RESULTS / f"pilot-{SEED}" if complete else OUT / "progress"
    folder.mkdir(parents=True, exist_ok=True)
    exported = {}
    for n, data in [
        ("training", rows),
        ("replays", chosen),
        ("training-summary", totals),
    ]:
        if data:
            path = folder / (n + ".csv")
            write_csv(path, data)
            exported[n] = sha(path)
    save(
        folder / "training-check.json",
        dict(
            complete=complete,
            batches=len(rows),
            plan_sha=sha(PLAN),
            arms=arms,
            files=exported,
            batch_hashes={
                a: [
                    read(OUT / a / f"step-{s}.json")["batch_sha"]
                    for s in range(FIRST, LAST + 1)
                ]
                for a in arms
            }
            if complete
            else {},
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--progress", action="store_true")
    p.add_argument("--arms", default="".join(ARMS))
    args = p.parse_args()
    inspect(args.arms, not args.progress)
