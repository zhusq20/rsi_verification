"""Verify recorded decisions, then measure credit and replay alternate tests offline."""

from collections import Counter
from game import (
    OUT,
    ARMS,
    BASE,
    STEPS,
    Allocation,
    lines,
    read,
    apply,
    schedule,
    requests,
)
from plan import assign
from report import write


def credit(rows, scores):
    result = Counter()
    for r, s in zip(rows, scores, strict=True):
        assert len(s) == 8 and set(s) <= set("PWRTI")
        wrong = "W" in s[4:]
        paid = r["reward"]
        positive = r["adv"] > 0
        full = s == "PPPPPPPP"
        result.update(
            positive=int(positive),
            wrong_paid=int(paid and wrong),
            wrong_positive=int(positive and wrong),
            full_positive=int(positive and full),
            blind_positive=int(positive and wrong and s[:4] == "PPPP"),
            wrong_mass=max(r["adv"], 0) * wrong,
            full_mass=max(r["adv"], 0) * full,
        )
    return result


def replay(alloc, step, ids, rows, scores):
    order, rank = alloc.decide(step, ids)
    traces = requests(
        alloc.arm, order, rank, lambda jobs: [scores[j][t] for j, t in jobs]
    )
    shadow = [
        dict(
            id=r["id"],
            slot=r["slot"],
            scores=s,
            round=step,
            valid="I" not in s,
            T=set(s) <= set("P-"),
            W=set(s) <= set("P-"),
        )
        for r, s in zip(rows, traces, strict=True)
    ]
    assign(shadow, "T", 42, step)
    alloc.observe(shadow)
    c = credit(shadow, scores)
    c.update(
        calls=sum(4 - s.count("-") for s in traces),
        active=sum(
            any(x["adv"] > 0 for x in shadow[i : i + 4]) for i in range(0, 48, 4)
        ),
    )
    return c


def verify(arm, batches):
    actual = Allocation(arm)
    alternatives = {a: Allocation(a) for a in ARMS}
    totals, rewinds = {}, {}
    trace = []
    for step, qs in enumerate(batches, 1):
        window = "early" if step <= 96 else "late"
        inherited = arm in "PR" and step <= 96
        folder = (BASE if inherited else OUT) / arm
        log = read(folder / f"step-{step}.json")
        rows = lines(folder / f"batch-{step}.jsonl")
        assert [(r["id"], r["slot"], r["seed"]) for r in rows] == [
            (q["id"], j, 91000000 + step * 128 + 4 * i + j)
            for i, q in enumerate(qs)
            for j in range(4)
        ]
        original = [(r["reward"], r["adv"]) for r in rows]
        ids = [q["id"] for q in qs]
        decision = actual.decide(step, ids)
        if not inherited:
            assert list(decision) == log["decision"]
        groups = apply(rows, step, actual, decision)
        assert original == [(r["reward"], r["adv"]) for r in rows]
        assert groups == log["groups"] and 48 <= groups["calls"] <= 72
        assert groups["active"] * 4 == log["update"]["active"]
        assert bool(groups["active"]) == log["update"]["updated"]
        scores = read(folder / f"audit-{step}.json")
        c = credit(rows, scores)
        c.update(
            **groups,
            programs=len(rows),
            steps=1,
            tokens=sum(len(r["tokens"]) for r in rows),
            seconds=log["seconds"],
            updates=int(log["update"]["updated"]),
        )
        for r, s in zip(rows, scores, strict=True):
            diff = any(
                x != "-" and (x == "P") != (y == "P") for x, y in zip(r["scores"], s)
            )
            c.update(
                changed=int(diff),
                changed_timeout=int(diff and "T" in r["scores"] + s),
                old_partial=int(s[1] == "P" and "W" in s[4:]),
                full=int(s == "PPPPPPPP"),
                invalid=int("I" in s),
                truncated=int(not r["stopped"]),
                blind=int(s[:4] == "PPPP" and "W" in s[4:]),
            )
        trace.append(dict(arm=arm, step=step, **c))
        for w in (window, "all"):
            totals.setdefault(w, Counter()).update(c)
        for a, alloc in alternatives.items():
            alt = replay(alloc, step, ids, rows, scores)
            rewinds.setdefault((window, a), Counter()).update(alt)
    return (
        trace,
        [dict(arm=arm, window=w, **c) for w, c in totals.items()],
        [dict(source=arm, window=w, rule=a, **c) for (w, a), c in rewinds.items()],
    )


def main():
    batches = schedule()
    assert len(batches) == STEPS
    all_data = [verify(a, batches) for a in ARMS]
    for name, rows in zip(("trace", "training", "replay"), zip(*all_data)):
        write(name + ".csv", [r for records in rows for r in records])


if __name__ == "__main__":
    main()
