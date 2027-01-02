"""Counterfactual replay. Fixed A answers, no model updates or held-out questions."""

import csv
import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path
from value import History, check, choose, gain

ROOT = Path(__file__).resolve().parent
BUDGET = 24


def priority(order, visible, tests, rule):
    # No calibration tax. Skip programs already eliminated in previous rounds.
    rank = {"random": lambda m: 0, "tied": lambda m: m != 4, "few": lambda m: m}
    active = [w for w, _ in visible]
    used = 0
    eligible = list(range(12))
    for rnd in range(3):
        checked = []
        for i in sorted(eligible, key=lambda i: rank[rule](active[i].bit_count())):
            cost = active[i].bit_count()
            if cost and used + cost <= BUDGET:
                used += cost
                active[i] &= tests[i][order[i][rnd]]
                checked.append(i)
        eligible = checked
    return active, used


def evaluate(batch, after, used):
    assert 0 <= used <= BUDGET
    stats = Counter(extra=used, steps=1)
    for (w, _, tests, audit), a in zip(batch, after, strict=True):
        z = check(w, 7, tests)
        u = z & audit[0] & audit[1] & audit[2] & audit[3]
        for k, target in [(4, z), (8, u)]:
            loss, proj = gain(w, a, target)
            stats[f"error_drop{k}"] += loss
            stats[f"projection{k}"] += proj
            stats[f"error{k}"] += gain(a, target, target)[0]
        stats["active"] += 0 < a < 15
        stats["zeroed"] += 0 < w < 15 and not a
        stats["split8"] += w == 15 and 0 < a < 15 and bool(u)
        stats["split_no8"] += w == 15 and 0 < a < 15 and not u
    return stats


def run(seed, data):
    history = History()
    totals = defaultdict(Counter)
    counts = Counter()
    for step, batch in enumerate(data, 1):
        rng = random.Random(7000000 + 1000 * int(seed) + step)
        rng.shuffle(batch)
        order = [rng.sample(range(3), 3) for _ in batch]
        visible = [(w, d) for w, d, _, _ in batch]
        tests = [t for _, _, t, _ in batch]
        totals["first_only"].update(evaluate(batch, [w for w, d in visible], 0))
        for mode in ["random", "tied", "few"]:
            after, used = priority(order, visible, tests, mode)
            totals[mode].update(evaluate(batch, after, used))
        # Position 0 is a uniform draw before seeing outcomes, for all learned rules.
        cost = 3 * visible[0][0].bit_count()
        features = [(w.bit_count(), d) for w, d in visible[1:]]
        for mode, metric, single in [
            ("reject", 2, False),
            ("project", 1, False),
            ("error_one", 0, True),
            ("error", 0, False),
        ]:
            actions = (7,) + choose(features, history, BUDGET - cost, metric, single)
            after = [
                check(w, s, t)
                for (w, _), s, t in zip(visible, actions, tests, strict=True)
            ]
            used = sum(
                w.bit_count() * s.bit_count()
                for (w, _), s in zip(visible, actions, strict=True)
            )
            totals[mode].update(evaluate(batch, after, used))
        w, d = visible[0]
        history.observe(w, d, [w & t for t in tests[0]])
        # Diagnostics computed independently of any action choice.
        for w, _, t, b in batch:
            if w != 15:
                continue
            z = check(w, 7, t)
            u = z & b[0] & b[1] & b[2] & b[3]
            counts["tied"] += 1
            for x in t:
                if 0 < x < 15:
                    counts["split"] += 1
                    counts["no4"] += z == 0
                    counts["no8"] += u == 0
                    counts["exact4"] += z == x
                    counts["exact8"] += u == x
    return totals, counts


def dump(name, rows):
    with (ROOT / name).open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main(path):
    summaries = []
    pool = defaultdict(Counter)
    splits = []
    for seed, data in json.loads(Path(path).read_bytes()).items():
        assert len(data) == 383 and all(len(b) == 12 for b in data)
        totals, counts = run(seed, data)
        splits.append(dict(seed=seed, **counts))
        for label, values in totals.items():
            pool[label].update(values)
            summaries.append(dict(seed=seed, policy=label, **values))
    for label, values in pool.items():
        summaries.append(dict(seed="all", policy=label, **values))
    dump("replay.csv", summaries)
    dump("splits.csv", splits)


if __name__ == "__main__":
    main(sys.argv[1])
