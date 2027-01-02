"""Separate archive availability, test quality, and demand under the same question schedule."""

from collections import Counter, defaultdict
from math import isclose

from diagnostics import RESULTS, table, write_csv, grade_weights
from freeze import SEED, load, batch
from selection import FIRST, LAST, key, QUOTA


def group(k, quality):
    if k not in quality:
        return "absent"
    return "passed" if quality[k] else "failed"


def audit(model, schedule, quality):
    folder = RESULTS / ("fixed-A" if model == "A" else f"online-{SEED}-{model}")
    events = table(folder / "events.csv")
    requests = defaultdict(set)
    direct = Counter()
    for r in events:
        s = int(r["step"])
        k = (r["id"], int(r["show"]))
        assert int(k in quality) == int(r["covered"])
        requests[s].add(k)
        direct[s] += int(r["direct"]) == 4
    exposure = Counter()
    hits = Counter()
    steps = []
    weights = Counter()
    for s in range(FIRST, LAST + 1):
        prompts = {key(q) for q in batch(schedule, s)}
        assert len(prompts) == 32 and requests[s] <= prompts
        exposure.update(prompts)
        hits.update(requests[s])
        target = requests[s].intersection(quality)
        prob = grade_weights(quality, target)
        weights.update(prob)
        count = len(target)
        priority = min(count, QUOTA)
        successful = sum(quality[k] for k in target)
        selected = sum(quality[k] * prob[k] for k in target)
        good = sum(quality[k] * v for k, v in prob.items())
        steps.append(
            dict(
                step=s,
                model=model,
                groups=32,
                triggers=len(requests[s]),
                all_literal=direct[s],
                covered=count,
                covered_pass=successful,
                hits=priority,
                hits_pass=selected,
                fallback=QUOTA - priority,
                fallback_pass=good - selected,
                expected_pass=good,
            )
        )
    assert len(exposure) == 800 and set(exposure.values()) == {4}
    assert hits.total() == len(events)
    risks = []
    for g in ("passed", "failed", "absent"):
        keys = [k for k in exposure if group(k, quality) == g]
        count = sum(hits[k] for k in keys)
        n = sum(exposure[k] for k in keys)
        mass = sum(weights[k] for k in keys)
        risks.append(
            dict(
                model=model,
                archive=g,
                prompts=len(keys),
                visits=n,
                triggers=count,
                distinct_prompts=sum(hits[k] > 0 for k in keys),
                trigger_pct=100 * count / n,
                expected_slots=mass,
                expected_per_prompt=mass / len(keys),
            )
        )
    assert isclose(risks[0]["expected_slots"] + risks[1]["expected_slots"], 200.0)
    u = sum(quality.values()) / len(quality)
    w = 200 / len(quality)
    # The identity is for the observed uniform distribution over archived prompts.
    cov = sum((v - u) * (weights[k] - w) for k, v in quality.items()) / len(quality)
    assert isclose(cov / w, risks[0]["expected_slots"] / 200 - u, abs_tol=1e-12)
    return risks, steps, requests


def main():
    assert SEED == 42
    plan, pool, schedule, bank = load()
    quality = {
        (r["id"], int(r["show"])): int(r["strict"]) for r in table(RESULTS / "bank.csv")
    }
    assert set(quality) == set(bank)
    dest = RESULTS / f"pilot-{SEED}"
    risks = []
    times = []
    periods = []
    triggers = {}
    for m in "ASRT":
        groups, steps, triggers[m] = audit(m, schedule, quality)
        risks.extend(groups)
        times.extend(steps)
        print(m, [r["triggers"] for r in groups])
        for start, n in [(FIRST + i, 25) for i in range(0, 100, 25)] + [(FIRST, 100)]:
            subset = [r for r in steps if start <= r["step"] < start + n]
            assert len(subset) == n
            periods.append(
                dict(
                    model=m,
                    start=start,
                    end=start + n - 1,
                    **{
                        k: sum(r[k] for r in subset)
                        for k in subset[0]
                        if k not in ("step", "model")
                    },
                )
            )
    cross = []
    for a, b in (("A", "S"), ("S", "R"), ("S", "T"), ("R", "T")):
        for group_id in ("passed", "failed", "absent"):
            c = Counter()
            for s in range(FIRST, LAST + 1):
                for q in batch(schedule, s):
                    k = key(q)
                    if group(k, quality) == group_id:
                        c[int(k in triggers[a][s]), int(k in triggers[b][s])] += 1
            cross.append(
                dict(
                    left=a,
                    right=b,
                    archive=group_id,
                    neither=c[0, 0],
                    left_only=c[1, 0],
                    right_only=c[0, 1],
                    both=c[1, 1],
                )
            )
    for f, rows in (
        ("trigger-risks", risks),
        ("trigger-steps", times),
        ("trigger-periods", periods),
        ("trigger-overlap", cross),
    ):
        write_csv(dest / f"{f}.csv", rows)


if __name__ == "__main__":
    main()
