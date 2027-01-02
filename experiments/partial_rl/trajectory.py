"""Descriptive only. Aggregate identical positions in the training stream."""

import json
import sys
from collections import Counter
from design import (
    ARMS,
    OUT,
    STEPS,
    read,
    save,
    schedule,
    load,
    apply,
    CHECKS,
    sample_start,
)
from metrics import full, partial, output


def roll(limit, arms=ARMS):
    sched = schedule(load("train"))
    series = []
    compare = []
    first = None
    for a in arms:
        seen = set()
        for j in range(1, limit + 1):
            root = OUT / a
            step = read(root / f"step-{j}.json")
            audit = read(root / f"audit-{j}.json")
            rows = [
                json.loads(line)
                for line in (root / f"batch-{j}.jsonl").read_text().splitlines()
            ]
            assert len(rows) == len(audit["scores"]) == 48
            assert [(r["id"], r["seed"]) for r in rows] == [
                (q["id"], sample_start(j) + i * 4 + slot)
                for i, q in enumerate(sched[j - 1])
                for slot in range(4)
            ]
            actual = [(r["reward"], r["adv"]) for r in rows]
            assert apply(rows, a, j) == step["groups"]
            assert actual == [(r["reward"], r["adv"]) for r in rows]
            if j == 1:
                initial = [(r["tokens"], r["scores"]) for r in rows]
                if first is None:
                    first = initial
                assert first == initial
            replay = [dict(r, scores=s[:4]) for r, s in zip(rows, audit["scores"])]
            apply(replay, a, j)
            c = Counter(step["groups"])
            c.update(
                changed=audit["changed"],
                different_reward=sum(
                    x["reward"] != y["reward"] for x, y in zip(rows, replay)
                ),
                different_adv=sum(x["adv"] != y["adv"] for x, y in zip(rows, replay)),
                programs=len(rows),
                groups=len(rows) // 4,
                updates=int(step["update"]["updated"]),
                norm=step["update"]["norm"],
                seconds=step["seconds"],
            )
            for i in range(0, 48, 4):
                group = rows[i : i + 4]
                ss = [
                    r["scores"] + s[4:]
                    for r, s in zip(group, audit["scores"][i : i + 4])
                ]
                q = group[0]["id"]
                t = any(r["scores"] == "PPPP" for r in group)
                has8 = any(map(full, ss))
                c["coexist"] += int(has8 and any(map(partial, ss)))
                for r, s in zip(group, ss):
                    pos = r["adv"] > 0
                    paid = pos and partial(s)
                    c.update(
                        tokens=len(r["tokens"]),
                        positive=int(pos),
                        eight=int(full(s)),
                        partial=int(partial(s)),
                        positive_eight=int(pos and full(s)),
                        positive_partial=int(paid),
                        positive_partial_without_T=int(paid and not t),
                        positive_partial_with_T=int(paid and t),
                        positive_partial_with_full=int(paid and has8),
                        positive_partial_after_full=int(paid and q in seen),
                        four_leak=int(r["scores"] == "PPPP" and "W" in s[4:]),
                        invalid=int("I" in s),
                        runtime=int("R" in s),
                        timeout=int("T" in s),
                    )
                if has8:
                    seen.add(q)
            series.append(dict(arm=a, step=j, **c))
        for start, end in [(0, limit), *zip([0] + CHECKS, CHECKS)]:
            if end > limit or (
                start == 0
                and end == limit
                and len(compare) > 0
                and compare[-1]["arm"] == a
            ):
                continue
            rows = series[-limit:][start:end]
            vals = {k: sum(row[k] for row in rows) for k in c}
            compare.append(dict(arm=a, start=start + 1, end=end, **vals))
    return series, compare


if __name__ == "__main__":
    n = int(sys.argv[1]) if len(sys.argv) > 1 else STEPS
    assert 0 < n <= STEPS
    series, compare = roll(n)
    prefix = "training" if n == STEPS else f"interim-{n}"
    output(OUT / f"{prefix}-steps.csv", series)
    output(OUT / f"{prefix}-windows.csv", compare)
    for r in compare:
        if r["start"] != 1 or r["end"] != n:
            continue
        print(
            *(
                f"{k}={r[k]}"
                for k in [
                    "arm",
                    "active",
                    "groups",
                    "updates",
                    "partial",
                    "eight",
                    "positive_partial",
                    "positive_partial_without_T",
                    "positive_partial_with_T",
                    "positive_partial_after_full",
                    "changed",
                ]
            )
        )
    if n == STEPS:
        save(OUT / "trajectory.json", dict(steps=n, arms=ARMS, checked=True))
