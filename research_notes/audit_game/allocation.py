"""Pair the audit choices on the same rollout groups used by the weak-repair replay."""

import random
import json
from concurrent.futures import ThreadPoolExecutor
from collections import Counter
import csv
from replay import HERE, RUN, endpoint, read
import numpy as np


def policy(s, order, rank, guard, priority):
    winners = [set(range(4)) for _ in order]
    spent = 0
    cap = 6 * len(order)
    depth = [0] * len(order)

    def check(i):
        nonlocal spent
        t = order[i][depth[i]]
        spent += len(winners[i])
        winners[i] = {j for j in winners[i] if s[i, j, t] == "P"}
        depth[i] += 1

    for i in range(len(order)):
        check(i)
    single = [i for i, g in enumerate(winners) if len(g) == 1]
    single_wrong = [i for i in single if "W" in s[i, next(iter(winners[i])), 4:]]
    skip = 0
    if guard:
        for i in sorted(single, key=rank.__getitem__):
            while depth[i] < 4 and spent < cap and winners[i]:
                check(i)
            if depth[i] < 4 and winners[i]:
                winners[i].clear()
                skip += 1
    for d in [1, 2, 3]:

        def key(i):
            return (priority and len(winners[i]) == 4, rank[i])

        for i in sorted(range(len(order)), key=key):
            if depth[i] == d and 0 < len(winners[i]) <= cap - spent:
                check(i)
    paid = np.array([[j in g for j in range(4)] for g in winners])
    pos = paid & ~paid.all(axis=1, keepdims=True)
    assert spent <= cap
    if guard:
        assert all(
            all(s[i, j, k] == "P" for k in range(4)) for i in single for j in winners[i]
        )
    wrong = (s[:, :, 4:] == "W").any(axis=2)
    full = (s == "P").all(axis=2)
    return Counter(
        calls=spent,
        wrong_positive=int((pos & wrong).sum()),
        full_positive=int((pos & full).sum()),
        single=len(single),
        single_wrong=len(single_wrong),
        single_wrong_positive=sum(int(bool(winners[i])) for i in single_wrong),
        skip=skip,
        positive=int(pos.sum()),
        groups_with_signal=int(pos.any(axis=1).sum()),
    )


def main():
    ids = [q["id"] for q in json.loads((RUN / "train.json").read_text())]
    by_q = {q: [] for q in ids}
    history = {q: [] for q in ids}
    # Keep only the calls that a 1.5-test uniform logging policy would have made.
    rng = random.Random(420383)
    with ThreadPoolExecutor(8) as pool:
        for batch in pool.map(read, range(1, 384)):
            more = set(rng.sample(range(12), 6))
            for g in range(12):
                visible = rng.sample(range(4), 1 + int(g in more))
                for r in batch[4 * g : 4 * g + 4]:
                    history[r["id"]].append(
                        [v if t in visible else "-" for t, v in enumerate(r["scores"])]
                    )
        for batch in pool.map(endpoint, range(0, 384, 4)):
            for r in batch:
                if r["id"] in by_q:
                    by_q[r["id"]].append(list(r["scores"]))
    rate = {}
    for q, h in history.items():
        h = np.array(h)
        rate[q] = ((h == "W").sum(0) + 1) / ((h != "-").sum(0) + 2)
    totals = {}
    step = 0
    for start in range(0, 64, 4):
        random.Random(42 + start).shuffle(ids)
        for k in range(0, len(ids), 12):
            qs = ids[k : k + 12]
            step += 1
            s = np.array([by_q[q][start : start + 4] for q in qs])
            rng = random.Random(42000 + step)
            order = [rng.sample(range(4), 4) for _ in qs]
            rank = rng.sample(range(len(qs)), len(qs))
            for mode in ("random", "hard", "mixed"):
                alt = []
                for g, q in enumerate(qs):
                    o = order[g]
                    sort = mode == "hard" or (mode == "mixed" and rng.random() < 0.75)
                    alt.append(
                        o[:1] + sorted(o[1:], key=lambda t: -rate[q][t]) if sort else o
                    )
                for guard in [False, True]:
                    for pr in [False, True]:
                        key = (mode, guard, pr)
                        totals.setdefault(key, Counter()).update(
                            policy(s, alt, rank, guard, pr)
                        )
    assert totals["random", False, False]["wrong_positive"] == 1505
    assert totals["random", False, True]["wrong_positive"] == 1234
    with (HERE / "allocation.csv").open("w") as f:
        w = csv.writer(f, lineterminator="\n")
        keys = list(next(iter(totals.values())))
        w.writerow(["mode", "guard", "priority", *keys])
        for key, v in totals.items():
            w.writerow([*key, *[v[k] for k in keys]])


if __name__ == "__main__":
    main()
