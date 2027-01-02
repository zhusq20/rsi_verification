"""Two-slot version of the nested screening analysis on unchanged requests."""

from collections import defaultdict
import argparse
import math

from diagnostics import RESULTS, table, write_csv
from screen_archive import candidates, DEST, screen

CAP = 2


def inclusion(others, cap=CAP):
    """Conditional inclusion for one available candidate with independent rivals."""
    assert cap >= 1
    pmf = [1.0]
    for p in others:
        assert 0 <= p <= 1
        new = [0.0] * (len(pmf) + 1)
        for j, mass in enumerate(pmf):
            new[j] += mass * (1 - p)
            new[j + 1] += mass * p
        pmf = new
    assert math.isclose(sum(pmf), 1)
    return sum(p * min(1, cap / (1 + j)) for j, p in enumerate(pmf))


def ranked(keys, support):
    out = {}
    for k in keys:
        ahead = sum(support[j] > support[k] for j in keys)
        equal = sum(support[j] == support[k] for j in keys)
        out[k] = min(1, max(0, CAP - ahead) / equal)
    assert math.isclose(sum(out.values()), min(CAP, len(keys)))
    return out


def apply(profiles):
    expected = useful = 0.0
    for k, (p, q) in profiles.items():
        assert 0 <= q <= p <= 1
        chance = inclusion([x for j, (x, _) in profiles.items() if j != k])
        expected += chance * p
        useful += chance * q
    assert 0 <= useful <= expected + 1e-9 and expected <= CAP + 1e-9
    return expected, useful


def batches(arm):
    root = RESULTS / ("fixed-A" if arm == "A" else f"online-42-{arm}")
    data = defaultdict(list)
    for q in table(root / "events.csv"):
        if q["covered"] == "1":
            data[int(q["step"])].append((q["id"], int(q["show"])))
    for t in range(301, 401):
        assert len(data[t]) == len({k for k, j in data[t]})
    return data


def profiles(bank):
    for count in range(11):
        result = {}
        for k, choices in bank.items():
            p = screen(choices, count, "public_small")
            result[k] = p["covered"], p["accepted"]
        yield f"screen-{count}", result


def totals(bank, arms):
    data = []
    support = {k: (len(set(r["step"] for r in g)), len(g)) for k, g in bank.items()}
    requests = {arm: batches(arm) for arm in arms}
    for label, options in list(profiles(bank)) + [
        ("ranked", None),
        ("any-upper", None),
    ]:
        for arm, batch in requests.items():
            for step, keys in batch.items():
                assert all(k in bank for k in keys)
                if label == "ranked":
                    probs = ranked(keys, support)
                    n = sum(probs.values())
                    useful = sum(
                        int(bank[k][0]["public_small"]) * probs[k] for k in keys
                    )
                elif label == "any-upper":
                    n = min(CAP, len(keys))
                    useful = min(
                        CAP,
                        sum(any(int(r["public_small"]) for r in bank[k]) for k in keys),
                    )
                else:
                    n, useful = apply({k: options[k] for k in keys})
                data.append(
                    dict(
                        model=arm,
                        rule=label,
                        step=step,
                        requests=len(keys),
                        matches=n,
                        passed=useful,
                        failed=n - useful,
                        unfilled=CAP - n,
                    )
                )
    summary = []
    for m, r in dict.fromkeys((r["model"], r["rule"]) for r in data):
        g = [z for z in data if z["model"] == m and z["rule"] == r]
        assert len(g) == 100
        sums = {
            k: sum(z[k] for z in g)
            for k in ("requests", "matches", "passed", "failed", "unfilled")
        }
        summary.append(
            dict(model=m, rule=r, **sums, precision=sums["passed"] / sums["matches"])
        )
    return data, summary


def run(full):
    if full:
        from bank_extended import program_groups

        bank = program_groups()
        data, summary = totals(bank, "ASRT")
        prefix = "all-budget"
        old = table(DEST / "budget-summary.csv")
        assert old == [
            {k: str(v) for k, v in r.items()} for r in summary if r["model"] == "A"
        ]
    else:
        bank = candidates()
        data, summary = totals(bank, "A")
        prefix = "budget"
    for name, rows in [("batches", data), ("summary", summary)]:
        write_csv(DEST / f"{prefix}-{name}.csv", rows, freeze=True)
    for row in summary:
        if row["rule"] in ("screen-0", "screen-2", "screen-10", "ranked", "any-upper"):
            print(
                row["model"],
                row["rule"],
                *(
                    round(row[k], 3)
                    for k in ("requests", "matches", "passed", "failed", "precision")
                ),
            )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--full", action="store_true")
    run(p.parse_args().full)
