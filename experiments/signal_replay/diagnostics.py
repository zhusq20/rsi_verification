"""Outcome-blind reconstruction of triggers, then join a separate training-only audit.

The original A continuation is a fixed trajectory, not an estimate of the effect of training.
The same program can be requested more than once. Cluster uncertainty by question ID.
"""

import csv
import io
from collections import Counter, defaultdict

import numpy as np

from freeze import HERE, OUT, SEED, load, source_rows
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
    save_text,
    select,
    sha,
    strict_score,
)

RESULTS = HERE / "results"
AUDIT = RESULTS / "bank.csv"
SCORES = RESULTS / f"pilot-{SEED}"
CONTRASTS = [("T", "R"), ("T", "S"), ("R", "S"), ("S", "A"), ("R", "A"), ("T", "A")]


def write_csv(path, rows, *, freeze=False):
    stream = io.StringIO()
    writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    save_text(path, stream.getvalue(), freeze=freeze)


def table(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def labels():
    assert (
        sha(AUDIT) == "fca3659d414f53d5bcad77bfe62d38f108226b73cb0019ba51dd5c134975cc33"
    )
    rows = table(AUDIT)
    return {
        (r["id"], int(r["show"])): {
            m: int(r[m])
            for m in (
                "tokens",
                "strict",
                "hidden",
                "hidden_passed",
                "public",
                "both_recheck",
            )
        }
        for r in rows
    }


def grade_weights(bank, target, quota=QUOTA):
    """Expected multiplicity under priority selection with uniform tie breaking."""
    assert len(bank) >= quota and target.issubset(bank)
    n = len(target)
    prob = min(1.0, quota / max(n, 1))
    fill = max(quota - n, 0) / max(len(bank) - n, 1)
    weights = {k: prob if k in target else fill for k in bank}
    assert abs(sum(weights.values()) - quota) < 1e-10
    return weights


def summary(weights, quality):
    n = sum(weights.values())
    return dict(
        slots=round(n, 8),
        prompts=sum(v > 0 for v in weights.values()),
        tasks=len({k[0] for k, v in weights.items() if v > 0}),
        **{
            m: sum(v * quality[k][m] for k, v in weights.items()) / n if n else None
            for m in ("strict", "hidden", "public", "tokens", "hidden_passed")
        },
    )


def cluster(weights1, weights0, quality, metric="strict"):
    """Cluster the entire observed history by task, keeping the realized slot weights fixed."""
    tasks = sorted({k[0] for k in quality})
    d = defaultdict(lambda: np.zeros(4))
    for k, item in quality.items():
        a, b = weights1.get(k, 0), weights0.get(k, 0)
        d[k[0]] += [a * item[metric], a, b * item[metric], b]
    x = np.array([d[k] for k in tasks])
    rng = np.random.default_rng(42200)

    def diff(x):
        a, u, b, v = x.T
        assert np.all(u > 0) and np.all(v > 0)
        return (a / u - b / v) * 100

    draws = np.concatenate(
        [diff(x[rng.integers(len(x), size=(500, len(x)))].sum(1)) for _ in range(40)]
    )
    lo, hi = np.percentile(draws, [2.5, 97.5])
    return dict(pp=diff(x.sum(0, keepdims=True))[0], lo=lo, hi=hi, tasks=len(x))


def training_support(schedule):
    hits, visits = Counter(), Counter()
    for step in range(201, FIRST):
        for k, g in groups(source_rows(schedule, step)):
            wins = sum(r["tests"] == BOTH for r in g)
            hits[k] += wins
            visits[k] += int(wins > 0)
    assert len(visits) == 800 and max(visits.values()) <= 4 and max(hits.values()) <= 16
    return hits, visits


def inspect_trajectory(arm, schedule, pool, bank, online):
    """Construct weights using only two training outcomes. Add source diagnostics separately."""
    from monitor import terminal, code

    by_task = {k[0] for k in bank}
    tally = Counter()
    slots = defaultdict(Counter)
    slots["bank"].update(bank.keys())
    batch_rows = []
    events = []
    for s in range(FIRST, LAST + 1):
        if online:
            f = OUT / arm / f"batch-{s}.jsonl"
            assert sha(f) == read(OUT / arm / f"step-{s}.json")["batch_sha"]
            rows = records(f)
        else:
            rows = source_rows(schedule, s)
        counts = strict_score(rows)
        c = Counter(dict(groups=32, **counts))
        target = set()
        for k, g in groups(rows):
            if not all(r["tests"][0] == "pass" and r["tests"] != BOTH for r in g):
                continue
            covered = k in bank
            exact = 0
            for r in g:
                direct = terminal(code(r)) == pool[k[0]]["pair"][k[1]][1].split()
                exact += int(direct)
            c.update(
                same_task=int(k[0] in by_task),
                covered=int(covered),
                direct=exact,
                any_direct=int(exact > 0),
                all_direct=int(exact == 4),
            )
            events.append(
                dict(
                    step=s,
                    id=k[0],
                    show=k[1],
                    covered=int(covered),
                    same_task=int(k[0] in by_task),
                    direct=exact,
                )
            )
            if covered:
                target.add(k)
                slots["covered"][k] += 1
                if exact == 4:
                    slots["four_literal"][k] += 1
        assert len(target) == c["covered"] and counts["stalled"] == sum(
            e["step"] == s for e in events
        )
        slots["target_expected"].update(grade_weights(bank, target))
        c["hit_capacity"] = min(QUOTA, len(target))
        c["fallback_slots"] = QUOTA - c["hit_capacity"]
        for a in ("R", "T"):
            subset = select(a, bank, rows, SEED, s)
            if a == arm:
                assert subset == read(OUT / arm / f"step-{s}.json")["replay"]
            c[a + "_hits"] = subset["hits"]
            for r in subset["selected"]:
                slots[a + "_draw"][key(r)] += 1
                if r["hit"]:
                    slots[a + "_hits"][key(r)] += 1
        batch_rows.append(dict(step=s, **c))
        tally.update(c)
    assert tally["T_hits"] == tally["hit_capacity"]
    return slots, dict(tally), events, batch_rows


def analyze(arm="A", online=False):
    plan, pool, schedule, bank = load()
    assert (online and arm in ARMS) or (not online and SEED == 42 and arm == "A")
    slots, counts, events, batches = inspect_trajectory(
        arm, schedule, pool, bank, online
    )
    if not online:
        assert [
            counts[m]
            for m in (
                "groups",
                "all_shown",
                "all_both",
                "recoverable",
                "stalled",
                "same_task",
                "covered",
            )
        ] == [3200, 2618, 875, 245, 1498, 456, 363]
    out = RESULTS / (f"online-{SEED}-{arm}" if online else "fixed-A")
    out.mkdir(exist_ok=True)
    write_csv(out / "batches.csv", batches)
    write_csv(out / "events.csv", events)
    # No audit data enter generation, trigger construction, ordering or fallback.
    quality = labels()
    assert quality.keys() == bank.keys()
    overview = {name: summary(w, quality) for name, w in slots.items()}
    intervals = {
        m: {
            k: cluster(slots[k], slots["bank"], quality, m)
            for k in ("covered", "target_expected")
            if slots[k].total()
        }
        for m in ("strict", "hidden")
    }
    support = training_support(schedule)
    keys = ("bank", "covered", "four_literal", "target_expected", "R_draw", "T_draw")
    detail = [
        dict(
            id=k[0],
            show=k[1],
            past_wins=support[0][k],
            past_visits=support[1][k],
            **{name: slots[name].get(k, 0) for name in keys},
            **quality[k],
        )
        for k in bank
    ]
    write_csv(out / "prompt_weights.csv", detail)
    strata = []
    for name in ("bank", "covered", "target_expected"):
        for v in (1, 2, 3, 4):
            w = {k: n for k, n in slots[name].items() if support[1][k] == v}
            strata.append(
                dict(weighting=name, successful_visits=v, **summary(w, quality))
            )
    write_csv(out / "history_support.csv", strata)
    result = dict(
        seed=SEED,
        arm=arm,
        online=online,
        bank_sha=plan["bank_sha256"],
        audit_sha=sha(AUDIT),
        counts=counts,
        summary=overview,
        cluster_pp=intervals,
    )
    save(out / "summary.json", result)
    print(arm, counts)
    for name in ("bank", "covered", "target_expected", "T_draw", "R_draw"):
        print(
            name,
            {
                k: round(v, 4) if v is not None else None
                for k, v in overview[name].items()
            },
        )
    print(intervals)
    return result


if __name__ == "__main__":
    import sys

    if len(sys.argv) == 1:
        analyze()
    else:
        for a in sys.argv[1]:
            analyze(a, True)
