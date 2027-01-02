"""Independent count recurrence and separation of candidate and competition effects."""

import argparse
from collections import Counter
from math import isclose
from diagnostics import write_csv, table
from screen_budget import batches, candidates, profiles, DEST, inclusion


def distribution(profile):
    """Joint mass of total available and first moment of successful ones at each count."""
    prob, mass = [1.0], [0.0]
    for p, q in profile:
        assert 0 <= q <= p <= 1
        old, earlier = prob, mass
        prob = [0.0] * (len(old) + 1)
        mass = [0.0] * (len(old) + 1)
        for j, x in enumerate(old):
            prob[j] += (1 - p) * x
            prob[j + 1] += p * x
            mass[j] += (1 - p) * earlier[j]
            mass[j + 1] += p * earlier[j] + q * x
    assert isclose(sum(prob), 1) and isclose(sum(mass), sum(q for p, q in profile))
    return prob, mass


def evaluate(before, after, cap):
    prob, mass = distribution(after)
    count = sum(min(j, cap) * x for j, x in enumerate(prob))
    passing = sum(min(1, cap / j) * m for j, m in enumerate(mass) if j)
    weight = min(1, cap / len(before)) if before else 0
    base = sum(before) * weight
    candidate = sum(q - y for (_, q), y in zip(after, before, strict=True)) * weight
    competition = sum(
        q * (inclusion([a[0] for j, a in enumerate(after) if i != j], cap) - weight)
        for i, (_, q) in enumerate(after)
    )
    assert competition >= -1e-12 and isclose(
        base + candidate + competition, passing, abs_tol=1e-12
    )
    return dict(
        passed=passing,
        available=count,
        failed=count - passing,
        net=passing - base,
        change_in_programs=candidate,
        less_competition=competition,
        unselected_pass=sum(a[1] for a in after) - passing,
    )


def run(full=False):
    if full:
        from bank_extended import program_groups

        profile = program_groups()
        arms = "ASRT"
    else:
        profile = candidates()
        arms = "A"
    ref = {
        (r["model"], r["rule"]): r
        for r in table(
            DEST / ("all-budget-summary.csv" if full else "budget-summary.csv")
        )
    }
    data = {m: batches(m) for m in arms}
    maxcap = max(len(g) for batch in data.values() for g in batch.values())
    out = []
    for label, series in profiles(profile):
        for model, batch in data.items():
            for cap in range(1, maxcap + 1):
                total = Counter()
                for keys in batch.values():
                    baseline = [int(profile[k][0]["public_small"]) for k in keys]
                    total.update(evaluate(baseline, [series[k] for k in keys], cap))
                if cap == 2:
                    r = ref[model, label]
                    assert isclose(total["passed"], float(r["passed"]))
                    assert isclose(total["available"], float(r["matches"]))
                count = int(label.split("-")[1])
                if cap == maxcap and model == "A":
                    x = next(
                        r
                        for r in table(DEST / "summary.csv")
                        if r["audit"] == "public_small" and int(r["added"]) == count
                    )
                    assert isclose(total["passed"], float(x["accepted"]))
                if count == 2 and (model == "A" or cap == 2):
                    print(
                        model,
                        cap,
                        *(
                            round(total[k], 4)
                            for k in (
                                "passed",
                                "net",
                                "change_in_programs",
                                "less_competition",
                            )
                        ),
                    )
                out.append(dict(model=model, added=count, cap=cap, **total))
    write_csv(
        DEST / ("all-capacities.csv" if full else "capacities.csv"), out, freeze=True
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--full", action="store_true")
    run(ap.parse_args().full)
