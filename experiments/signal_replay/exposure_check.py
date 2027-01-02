"""Independent exact tests using subsets by size and a binomial sign count.

Runs on the exported tables with the standard library alone.
"""

from collections import defaultdict
import csv
from functools import lru_cache
from math import comb, isclose
from pathlib import Path

ROOT = Path(__file__).resolve().parent / "results/uniform-exposure"


def rows(file):
    with (ROOT / (file + ".csv")).open() as f:
        return list(csv.DictReader(f))


@lru_cache(None)
def selected_mass(negative, zero, positive, draws):
    """Dynamic programming over inclusion or omission of each nonzero value."""
    if draws > (negative + zero + positive) // 2:
        n = negative + zero + positive
        return {
            positive - negative - x: w
            for x, w in selected_mass(negative, zero, positive, n - draws).items()
        }
    # The distribution of selected +1, -1, 0 values only needs support through draws.
    buckets = [defaultdict(int) for _ in range(draws + 1)]
    buckets[0][0] = 1
    for j, value in enumerate([-1] * negative + [1] * positive):
        for size in range(min(draws, j + 1), 0, -1):
            target = buckets[size]
            for prior, multiplicity in buckets[size - 1].items():
                target[prior + value] += multiplicity
    out = defaultdict(int)
    for k in range(max(0, draws - zero), draws + 1):
        copies = comb(zero, draws - k)
        for score, w in buckets[k].items():
            out[score] += w * copies
    assert sum(out.values()) == comb(negative + zero + positive, draws)
    return dict(out)


def signed(signed_values):
    a, b = [sum(abs(t) == z for t in signed_values) for z in (1, 2)]
    crit = abs(sum(signed_values))
    tail = 0
    for x in range(a + 1):
        for y in range(b + 1):
            if abs(2 * x - a + 2 * (2 * y - b)) >= crit:
                tail += comb(a, x) * comb(b, y)
    return tail / (2 ** (a + b))


def value(r, m, t):
    a, *b = m.split("-")
    return int(r[a + "_" + t]) - (int(r[b[0] + "_" + t]) if b else 0)


def audit():
    data = rows("prompts")
    counts = 0
    for r in rows("contrasts"):
        if r["contrast"] != "R-S":
            continue
        m, t = r["contrast"], r["metric"]
        subset = [
            q
            for q in data
            if r["group"] == "all"
            or ((r["group"] == "verified") == bool(int(q["verified"])))
        ]
        scores = [value(q, m, t) for q in subset]
        v = [value(q, m, t) for q in subset if int(q["times"])]
        n, j = len(scores), len(v)
        exact = selected_mass(scores.count(-1), scores.count(0), scores.count(1), j)
        limit = abs(n * sum(v) - j * sum(scores))
        p = sum(
            w for x, w in exact.items() if abs(n * x - j * sum(scores)) >= limit
        ) / sum(exact.values())
        assert p == float(r["sharp_p"])
        assert isclose(
            (sum(v) / j - (sum(scores) - sum(v)) / (n - j)) * 100,
            float(r["diff"]),
            abs_tol=1e-10,
        )
        counts += 1
    q = defaultdict(list)
    for r in data:
        q[r["id"]].append(r)
    for r in rows("within"):
        signed_values = []
        for pair in q.values():
            if len(pair) != 2 or sum(int(z["times"]) > 0 for z in pair) != 1:
                continue
            x, y = sorted(pair, key=lambda z: int(z["times"]), reverse=True)
            if int(r["distinct"]) and x["archive"] == y["archive"]:
                continue
            signed_values.append(
                value(x, r["contrast"], r["metric"])
                - value(y, r["contrast"], r["metric"])
            )
        assert len(signed_values) == int(r["n"])
        assert signed(signed_values) == float(r["sharp_p"])
        counts += 1
    print(counts, "assignment and orientation probabilities exactly reproduced")


if __name__ == "__main__":
    audit()
