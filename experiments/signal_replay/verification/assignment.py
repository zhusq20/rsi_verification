"""Verify allocation, timing, and exposure using the released response identifiers."""

from collections import Counter, defaultdict
from statistics import mean
import math
import random

from . import ROOT, PILOT, validated_csv, rows, prompt, total, matches, obj, sha


def sources():
    bank = {prompt(r): r for r in rows(ROOT / "full-bank/first.csv")}
    probes = {
        (r["model"], prompt(r)): r
        for r in validated_csv(ROOT / "train-small/probe/ASRT")
    }
    assert len(bank) == 420 and len(probes) == 3200
    return bank, probes


def incremental():
    bank, programs = sources()
    p = ROOT / "incremental"
    meta = obj(p / "audit.json")
    assert all(
        sha(p / (name + ".csv")) == value for name, value in meta["files"].items()
    )
    summary = {
        (r["trajectory"], r["reference"], r["audit"], r["metric"], r["weights"]): r
        for r in rows(p / "contrasts.csv")
    }
    record = {
        (r["trajectory"], r["reference"], r["audit"]): r
        for r in rows(p / "reference/summary.csv")
    }
    answer = {}
    for m in "ASRT":
        folder = ROOT / ("fixed-A" if m == "A" else f"online-42-{m}")
        eligible = defaultdict(set)
        for r in rows(folder / "events.csv"):
            if int(r["covered"]):
                eligible[int(r["step"])].add(prompt(r))
        live = {
            (int(r["step"]), prompt(r)): r
            for r in rows(p / "allocation.csv")
            if r["trajectory"] == m
        }
        draws = defaultdict(Counter)
        probabilities = defaultdict(list)
        for t in range(301, 401):
            perm = sorted(bank)
            random.Random(f"replay-v1/42/{t}").shuffle(perm)
            target = eligible[t]
            priority = [q for v in (True, False) for q in perm if (q in target) == v]
            for q in set(perm[:2] + priority[:2]):
                r = live.pop((t, q))
                assert int(r["hit"]) == int(q in target)
                for name, order in [("R", perm), ("T", priority)]:
                    index = order.index(q)
                    assert int(r[name]) == int(index < 2)
                    if index < 2:
                        assert index == int(r["rank_" + name])
                        draws[name][q] += 1
            k = len(target)
            for q in bank:
                probabilities[q].append(
                    min(1, 2 / k) if q in target else max(2 - k, 0) / (420 - k)
                )
        assert not live
        for r in rows(p / "weights.csv"):
            if r["trajectory"] != m:
                continue
            q = prompt(r)
            matches(sum(probabilities[q]), r["priority"])
            matches(
                1 - math.prod(1 - v for v in probabilities[q]), r["priority_distinct"]
            )
            assert [draws[a][q] for a in "RT"] == [int(r[k]) for k in "RT"]
        for ref in "AS":
            for grade in ("strict", "intersection"):
                report = record[m, ref, grade]
                for field, col in [
                    ("history", "gross"),
                    ("new", "additional"),
                    ("shared", "shared"),
                ]:
                    y = {
                        q: int(r[grade])
                        * {
                            "history": 1,
                            "new": 1 - int(programs[ref, q][grade]),
                            "shared": int(programs[ref, q][grade]),
                        }[field]
                        for q, r in bank.items()
                    }
                    actual = summary[m, ref, grade, field, "draw"]
                    expected = summary[m, ref, grade, field, "expected"]
                    r, t = (sum(y[q] * draws[k][q] for q in bank) for k in "RT")
                    first = sum(y.values()) * 200 / 420
                    second = sum(y[q] * sum(probabilities[q]) for q in bank)
                    matches(r, actual["uniform"])
                    matches(t, actual["priority"])
                    matches(t - r, report[col])
                    matches(first, expected["uniform"])
                    matches(second, expected["priority"])
                    matches(second - first, report["mean_" + col])
                    if m == "T" and field == "new":
                        answer[ref + "_" + grade] = [r, t]
    assert answer == dict(
        A_strict=[27, 27],
        S_strict=[17, 17],
        A_intersection=[25, 24],
        S_intersection=[17, 15],
    )
    g = rows(p / "reference/joint.csv")
    matches(sum(float(r["probability"]) for r in g), 1)
    z = record["T", "A", "strict"]
    matches(
        sum(
            float(r["probability"])
            for r in g
            if int(r["gross"]) < 0 < int(r["additional"])
        ),
        z["opposite"],
    )
    return answer


def allocation_p(d, y):
    n, k = len(d), len(y)
    dp = Counter({(0, 0): 1})
    for v, m in Counter(d).items():
        other = Counter()
        for (j, s), w in dp.items():
            for z in range(min(m, k - j) + 1):
                other[j + z, s + v * z] += w * math.comb(m, z)
        dp = other
    den = sum(v for (j, s), v in dp.items() if j == k)
    assert den == math.comb(n, k)
    lim = abs(sum(y) * n - sum(d) * k)
    return (
        sum(v for (j, s), v in dp.items() if j == k and abs(s * n - sum(d) * k) >= lim)
        / den
    )


def reuse():
    bank, programs = sources()
    chosen = defaultdict(list)
    for r in rows(PILOT / "replays.csv"):
        if r["model"] == "R":
            chosen[prompt(r)].append(int(r["step"]))
    assert len(chosen) == 165
    base = ROOT / "uniform-exposure"
    matches_in_rows = {prompt(r): r for r in rows(ROOT / "other-display/prompts.csv")}
    for r in rows(base / "prompts.csv"):
        q = prompt(r)
        alt = (q[0], 1 - q[1])
        assert sorted(chosen.get(q, [])) == list(map(int, r["steps"].split()))
        assert bool(int(r["exposed"])) == (q in chosen)
        for m in "ASR":
            for field in ("same_code", "intersection", "invalid"):
                assert int(programs[m, q][field]) == int(r[m + "_" + field])
            for v, c in [("own", q), ("other", alt)]:
                exact = int(bank[q]["program"] == programs[m, c]["program"])
                assert (
                    exact
                    == int(matches_in_rows[q][m + "_" + v + "_source"])
                    == int(matches_in_rows[q][m + "_" + v + "_tokens"])
                )
    summary = {}
    for field in ("same_code", "intersection"):
        vals = {
            q: int(programs["R", q][field]) - int(programs["S", q][field]) for q in bank
        }
        x, y = (
            [v for q, v in vals.items() if (q in chosen) == sel]
            for sel in (True, False)
        )
        contrast = next(
            r
            for r in rows(base / "contrasts.csv")
            if (r["group"], r["contrast"], r["metric"]) == ("all", "R-S", field)
        )
        matches(100 * (mean(x) - mean(y)), contrast["diff"])
        assert math.isclose(
            allocation_p(x + y, x), float(contrast["sharp_p"]), rel_tol=1.0e-11
        )
        summary[field] = round(100 * (mean(x) - mean(y)), 4)
        within = rows(base / "within.csv")
        for distinct, n in [(0, 89), (1, 70)]:
            delta = []
            cross = []
            for q in chosen:
                alt = (q[0], 1 - q[1])
                if (
                    alt not in bank
                    or alt in chosen
                    or (distinct and bank[alt]["program"] == bank[q]["program"])
                ):
                    continue
                delta.append(vals[q] - vals[alt])
                du, dv = [
                    int(matches_in_rows[k]["R_other_source"])
                    - int(matches_in_rows[k]["S_other_source"])
                    for k in (q, alt)
                ]
                cross.append(du - dv)
            assert len(delta) == n
            ref = next(
                r
                for r in within
                if int(r["distinct"]) == distinct
                and r["metric"] == field
                and r["contrast"] == "R-S"
            )
            matches(100 * mean(delta), ref["diff"])
            if distinct:
                ref = next(
                    r
                    for r in rows(ROOT / "other-display/within.csv")
                    if r["label"] == "source" and r["direction"] == "other"
                )
                matches(100 * mean(cross), ref["diff"])
    return summary


def timing():
    bank, _ = sources()
    p = ROOT / "uniform-timing"
    assignment = defaultdict(set)
    for r in rows(PILOT / "replays.csv"):
        if r["model"] == "R":
            assignment[prompt(r)].add(int(r["step"]))
    visits = {(prompt(r), int(r["step"])): r for r in rows(p / "visits.csv")}
    assert len(visits) == 1680 and total(visits.values(), "earlier") == 337
    for (q, t), r in visits.items():
        assert int(r["earlier"]) == int(any(s < t for s in assignment[q]))
        assert int(r["future"]) == int(any(s >= t for s in assignment[q]))
        assert int(r["times"]) == len(assignment[q])
    for m, fam in [("R", "RT"), ("S", "AS")]:
        data = ROOT / "comparisons" / fam
        hidden = {r["program"]: r for r in rows(data / "checks.csv")}
        small = {
            r["program"]: r["small"]
            for r in rows(ROOT / "train-small/comparisons" / fam / "checks.csv")
        }
        counts = defaultdict(Counter)
        for r in rows(data / "answers.csv"):
            q = prompt(r)
            if r["model"] != m or q not in bank:
                continue
            h = r["program"]
            same = int(bank[q]["program"] == h)
            passed = int(
                bool(h)
                and int(r["joint"])
                and set(hidden[h]["public"]) <= {"P"}
                and hidden[h]["extra"] == "P" * 10
            )
            good = int(bool(passed) and set(small[h]) <= {"P"})
            counts[q, int(r["step"])].update(
                same_code=same,
                intersection=good,
                joint=int(r["joint"]),
                strict=passed,
                old_good=same * good,
                old_bad=same * (1 - good),
                other_good=(1 - same) * good,
                stalled=int(r["kind"] == "tie_rejected"),
            )
        assert visits.keys() == counts.keys()
        for k, c in counts.items():
            assert all(int(visits[k][m + "_" + name]) == n for name, n in c.items())
    contrasts = {}
    for r in rows(p / "contrasts.csv"):
        if r["model"] != "R-S" or r["subset"] != "all":
            continue
        mode, field = r["mode"], r["metric"]
        a = b = 0
        for (q, t), u in visits.items():
            x = int(u["future" if mode == "future" else "earlier"])
            y = int(u["R_" + field]) - int(u["S_" + field])
            count = len(assignment[q])
            prob = 1 - (418 / 420) ** (401 - t if mode == "future" else t - 301)
            if mode == "order":
                prob = 1 - math.comb(401 - t, count) / math.comb(100, count)
            a += (x - prob) * y / 4
            b += prob * (1 - prob)
        matches(b, r["weight"])
        matches(100 * a / b, r["diff"])
        if r["draws"]:
            matches((int(r["at_least"]) + 1) / (int(r["draws"]) + 1), r["sharp_p"])
        if field in ("same_code", "intersection"):
            contrasts[mode + "_" + field] = round(100 * a / b, 4)
    return contrasts


def substring():
    p = ROOT / "uniform-reuse"
    records = rows(p / "substring.csv")
    assert records == rows(p / "substring-repeat.csv")
    n = failed = 0
    for r in records:
        x = r["text"]
        # All pairs of disjoint equal substrings, allowing an arbitrary separation.
        answer = max(
            [0]
            + [
                k
                for k in range(1, len(x) // 2 + 1)
                for i in range(len(x) - 2 * k + 1)
                if x[i : i + k] in x[i + k :]
            ]
        )
        assert answer == int(r["expected"])
        ok = int(answer == int(r["touching"]))
        assert int(r["R"]) == int(r["T"]) == int(r["history0"]) == ok
        if int(r["binary"]):
            assert all(int(r[k]) for k in ("A", "S", "history1"))
            n += 1
            failed += 1 - ok
    assert (n, failed) == (1020, 280)
    return [n, failed]
