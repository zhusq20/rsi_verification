"""Check historical success, fixed-log selection and the Codeforces comparison."""

from collections import Counter, defaultdict
from statistics import mean
from . import ROOT, group, matches, obj, prompt, rows, sha, total


def contest_history():
    path = ROOT / "archive"
    samples = group(rows(path / "candidates.csv"), "trajectory")
    early = rows(path / "earlier-candidates.csv")
    audits = rows(path / "checks.csv")
    prev = rows(path / "earlier-checks.csv")
    scores = {r["program"]: r for r in audits + prev}
    assert len(scores) == len(audits) + len(prev) == 5889
    for r in scores.values():
        s = r["statuses"]
        assert int(r["strict"]) == int(set(s) == {"P"})
        assert int(r["hidden"]) == int(s[-10:] == "P" * 10)
        if "public" in r:
            assert int(r["public"]) == int(set(s[:-10]) == {"P"})
    second = rows(path / "checks-repeat.csv")
    assert len(audits) == len(second)
    for r in second:
        old = scores[r["program"]]
        for f in ("id", "strict", "hidden", "public", "recheck"):
            assert old[f] == r[f]
    summaries = rows(path / "trajectories.csv")
    assert len(summaries) == len(samples) == 10
    gaps = {}
    for r in summaries:
        track = r["trajectory"]
        first = [t for t in samples[track] if int(t["first"])]
        assert len(first) == len(set(map(prompt, first))) == int(r["bank"])
        assert len({t["id"] for t in first}) == int(r["tasks"])
        assert total(first, "requests") == int(r["covered"])
        assert sum(int(t["requests"]) > 0 for t in first) == int(r["unique_requested"])
        matches(sum(float(t["expected_slots"]) for t in first), 200)
        for m in ("strict", "hidden", "recheck"):
            a = [int(scores[t["program"]][m]) for t in first]
            assert sum(a) == int(r[m + "_bank"])
            picked = (
                sum(
                    y * float(t["expected_slots"])
                    for y, t in zip(a, first, strict=True)
                )
                / 200
            )
            matches(picked, r[m + "_priority"])
            gap = 100 * (picked - mean(a))
            matches(gap, r[m + "_diff_pp"])
            assert sum(
                y * int(t["requests"]) for y, t in zip(a, first, strict=True)
            ) == int(r[m + "_covered"])
            if m == "strict":
                gaps[track] = round(gap, 3)
                assert gap < 0
    candidates = samples["A-42"]
    assert len(candidates) == 4662 and len({q["program"] for q in candidates}) == 2541
    bank = defaultdict(list)
    for q in candidates:
        bank[prompt(q)].append(q)
    for r in rows(path / "choice.csv"):
        totals = Counter()
        for series in bank.values():
            v = [int(scores[t["program"]][r["outcome"]]) for t in series]
            w = 1.0 if r["weight"] == "uniform" else float(series[0][r["weight"]])
            totals.update(
                n=w,
                earliest=w * v[0],
                latest=w * v[-1],
                random_success=w * mean(v),
                any_success_bound=w * max(v),
                all_success=w * min(v),
            )
        for f, t in totals.items():
            matches(t, r[f])
    events = rows(ROOT / "fixed-A/events.csv")
    ceiling = []
    for w in rows(path / "windows.csv"):
        groups = defaultdict(list)

        def identity(q):
            return prompt(q) if w["match"] == "exact" else q["id"]

        for c in early + candidates:
            if int(w["start"]) <= int(c["step"]) <= int(w["end"]):
                groups[identity(c)].append(c)
        use = Counter(map(identity, events))
        count = Counter(events=len(events))
        for k, n in use.items():
            if k not in groups:
                continue
            ordered = sorted(groups[k], key=lambda q: (int(q["step"]), int(q["slot"])))
            count["available"] += n
            for m in ("strict", "hidden"):
                v = [int(scores[t["program"]][m]) for t in ordered]
                count[m + "_first"] += n * v[0]
                count[m + "_any"] += n * max(v)
        for f, v in count.items():
            assert v == int(w[f])
        ceiling.append(count["strict_any"])
    assert ceiling[0] == 134 and ceiling[-1] == 202
    return dict(
        candidates=len(candidates), programs=2541, strict_any=ceiling, gaps=gaps
    )


def cf_item_key(row):
    return row["seed"], row["arm"], row["request"], int(row["cap"])


def cf_retrieval():
    folder = ROOT / "codeforces"
    items = defaultdict(dict)
    for r in rows(folder / "items.csv"):
        items[cf_item_key(r)][r["id"]] = r
    summaries = rows(folder / "trajectories.csv")
    assert len(summaries) == len(items) == 36
    output = defaultdict(list)
    for r in summaries:
        seed, arm, kind, capacity = cf_item_key(r)
        source = folder / f"groups-{seed}-{arm}.csv"
        assert obj(source.with_suffix(".json"))["groups"] == sha(source)
        old = defaultdict(list)
        requests = defaultdict(set)
        visits = Counter()
        for s in rows(source):
            k = s["id"]
            step = int(s["step"])
            xs = s["scores"].split()
            zs = s["audit"].split()
            weak = sum(x[1] == "P" for x in xs)
            strong = xs.count("PPPP")
            assert int(s["n_weak"]) == weak and int(s["n_strong"]) == strong
            assert len(xs) == len(zs) == 4
            if step <= 255:
                for j, (x, y) in enumerate(zip(xs, zs, strict=True)):
                    if x == "PPPP":
                        old[k].append(
                            (step, j, int(y[4:] == "PPPP"), int(y == "P" * 8))
                        )
            else:
                assert 257 <= step <= 383
                if not strong and (weak == 4 or kind == "broad"):
                    requests[step].add(k)
                    visits[k] += 1
        slots = 127 * capacity
        assert slots == int(r["slots"]) and len(old) == int(r["bank"])
        weights = Counter()
        priority = 0
        for step in range(257, 384):
            found = requests[step].intersection(old)
            take = min(capacity, len(found))
            priority += take
            for k in old:
                weights[k] += (
                    take / len(found)
                    if k in found
                    else (capacity - take) / (len(old) - len(found))
                )
        assert priority == int(r["priority"]) and sum(visits.values()) == int(
            r["requested"]
        )
        matches(sum(weights.values()), slots)
        item = items[cf_item_key(r)]
        assert len(item) == 383
        for k, t in item.items():
            assert int(t["archived"]) == int(k in old)
            assert int(t["requests"]) == visits[k]
            matches(weights[k], t["weight"])
            if k in old:
                assert (
                    tuple(int(t[f]) for f in ("step", "slot", "passes", "all_again"))
                    == old[k][0]
                )
                assert int(t["any_pass"]) == max(s[2] for s in old[k])
        assert sum(visits[k] for k in old) == int(r["covered"])
        for pos, tag in [(2, ""), (3, "_recheck")]:
            base = mean(v[0][pos] for v in old.values())
            exp = sum(weights[k] * v[0][pos] for k, v in old.items()) / slots
            matches(100 * base, r["uniform" + tag])
            matches(100 * exp, r["expected" + tag])
            matches(100 * (exp - base), r["gap" + tag])
            if not tag and kind == "full" and capacity == 2:
                output[arm].append(100 * (exp - base))
    assert len(output) == 4 and all(len(v) == 3 for v in output.values())
    return {m: round(mean(v), 3) for m, v in output.items()}


def cf_effects():
    folder = ROOT / "codeforces"
    x = rows(folder / "endpoints.csv")
    by = defaultdict(lambda: defaultdict(list))
    for r in x:
        by[r["split"], "all"][r["seed"], r["arm"]].append(r)
        if int(r["eligible"] or 0):
            by[r["split"], "eligible"][r["seed"], r["arm"]].append(r)
    out = {}
    for r in rows(folder / "effects.csv"):
        cases = by[r["split"], r["band"]]
        n = int(r["tasks"])
        f = r["metric"]
        a, b = r["contrast"].split("-")
        left = []
        right = []
        for s in ("42", "142", "242"):

            def fractions(m):
                z = {i["id"]: int(i[f]) / int(i["n"]) for i in cases[s, m]}
                assert len(z) == len(cases[s, m]) == n
                return z

            p, q = fractions(a), fractions(b)
            assert p.keys() == q.keys()
            left.append(100 * mean(p.values()))
            right.append(100 * mean(q.values()))
            matches(left[-1] - right[-1], r["pp" + s])
        matches(mean(left), r["left"])
        matches(mean(right), r["right"])
        matches(mean(left) - mean(right), r["pp"])
        if (a, b) == ("E", "F") and f == "full" and r["band"] == "all":
            out[r["split"]] = round(float(r["pp"]), 2)
    assert out["train"] == 6.47 and out["new"] == 0.34
    return out


def screen_probabilities():
    """Enumerate all 1,024 subsets via test-bit masks for each archived prompt."""
    path = ROOT / "archive"
    old = {r["program"]: r for r in rows(path / "checks.csv")}
    small = {r["program"]: r["statuses"] for r in rows(ROOT / "full-bank/checks.csv")}
    bank = defaultdict(list)
    for r in rows(path / "candidates.csv"):
        if r["trajectory"] != "A-42":
            continue
        h = r["program"]
        a = old[h]
        t = a["statuses"]
        mask = sum((1 << i) for i, v in enumerate(t[-10:]) if v == "P")
        good = int(set(t[:-10] + small[h]) == {"P"})
        bank[prompt(r)].append((mask, good))
    counts = Counter(bin(s).count("1") for s in range(1024))
    result = defaultdict(dict)
    for k, series in bank.items():
        outcomes = Counter()
        for subset in range(1024):
            n = bin(subset).count("1")
            for bits, y in series:
                if bits & subset == subset:
                    outcomes[n, y] += 1
                    break
        for n, denom in counts.items():
            result[n][k] = (
                (outcomes[n, 1] + outcomes[n, 0]) / denom,
                outcomes[n, 1] / denom,
            )
    assert sum(g for _, g in result[0].values()) == 284
    for r in rows(ROOT / "screens/prompt.csv"):
        if r["audit"] == "public_small":
            p, q = result[int(r["added"])][prompt(r)]
            matches(p, r["covered"])
            matches(q, r["accepted"])
    return result


def simultaneous(keys, profile):
    """Track the number of remaining programs and total passing mass jointly."""
    pmf = {(0, 0): 1.0}
    for k in keys:
        p, q = profile[k]
        nxt = Counter()
        for (n, y), w in pmf.items():
            for i, j, v in ((0, 0, 1 - p), (1, 0, p - q), (1, 1, q)):
                if v > 0:
                    nxt[n + i, y + j] += w * v
        pmf = nxt
    matches(sum(pmf.values()), 1)
    return pmf


def screening():
    folder = ROOT / "screens"
    profile = screen_probabilities()
    panels = {}
    for m in "ASRT":
        ev = rows(ROOT / ("fixed-A" if m == "A" else "online-42-" + m) / "events.csv")
        by = defaultdict(list)
        for r in ev:
            if int(r["covered"]):
                by[r["step"]].append(prompt(r))
        assert all(len(s) == len({x[0] for x in s}) for s in by.values())
        panels[m] = by
    assert [sum(len(g) > 2 for g in panels[m].values()) for m in "AT"] == [70, 6]
    allcounts = {}
    for m, by in panels.items():
        for n in range(11):
            totals = defaultdict(Counter)
            for g in by.values():
                pmf = simultaneous(g, profile[n])
                unselected = sum(profile[n][k][1] for k in g)
                uniform = sum(profile[0][k][1] for k in g)
                for cap in range(1, 9):
                    passes = sum(
                        v * y * min(1, cap / k) for (k, y), v in pmf.items() if k
                    )
                    available = sum(v * min(cap, k) for (k, y), v in pmf.items())
                    frac = min(1, cap / len(g))
                    totals[cap].update(
                        passed=passes,
                        available=available,
                        failed=available - passes,
                        net=passes - uniform * frac,
                        change_in_programs=(unselected - uniform) * frac,
                        less_competition=passes - unselected * frac,
                        unselected_pass=unselected - passes,
                    )
            for cap, t in totals.items():
                allcounts[m, n, cap] = t
    for r in rows(folder / "all-capacities.csv"):
        for f, v in allcounts[r["model"], int(r["added"]), int(r["cap"])].items():
            matches(v, r[f])
    for r in rows(folder / "filled.csv"):
        t = allcounts[r["model"], int(r["added"]), 2]
        matches(t["passed"], r["matched_pass"])
        matches(t["available"], r["matched"])
        matches(t["passed"] + float(r["fallback_pass"]), r["total"])
        matches(200 * 284 / 420, r["uniform"])
        matches(float(r["total"]) - float(r["uniform"]), r["gap"])
        assert float(r["gap"]) < 0
    return {m: [round(allcounts[m, n, 2]["passed"], 2) for n in (0, 2)] for m in panels}
