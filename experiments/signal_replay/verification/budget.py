"""Rebuild finite-pool probabilities by recursion and two-slot totals by count states."""

from collections import defaultdict
from functools import lru_cache
from math import fsum
from . import BASE, ROOT, PILOT, rows, obj, sha, matches
from .resampling import event, DEST as DRAWS

RESULTS = ROOT / "candidate-budget"
METHODS = ("archive", "draw", "archive_first", "draw_first")
K = (1, 2, 4, 8, 12)


@lru_cache(maxsize=None)
def sequence(a, b, c, k):
    """a reject, b candidate that fails, c candidate that passes the audit.

    Return hit, first-valid, any-valid, and any-valid with a reject.
    """
    assert a >= 0 and b >= 0 and c >= 0 and 0 <= k <= a + b + c
    if not k:
        return 0.0, 0.0, 0.0, 0.0
    n = a + b + c
    hit = first = good = active = 0.0
    if a:
        p, q, v, _ = sequence(a - 1, b, c, k - 1)
        hit += a * p
        first += a * q
        good += a * v
        active += a * v
    if b:
        _, _, v, s = sequence(a, b - 1, c, k - 1)
        hit += b
        good += b * v
        active += b * s
    if c:
        hit += c
        first += c
        good += c
        # A passing first draw needs one subsequent reject. Relabel rejects as passes.
        active += c * sequence(c - 1 + b, 0, a, k - 1)[2]
    return hit / n, first / n, good / n, active / n


def cap(records):
    """Expected selections for any weighted subpopulation by eligible count.

    Every tuple (p, q, h1, ...) has eligibility p. Subsequent components
    are unconditional per-item contributions on eligibility, zero otherwise.
    """
    d = len(records[0])
    state = {0: [1.0] + [0.0] * (d - 1)}
    for p, *weights in records:
        nxt = defaultdict(lambda: [0.0] * d)
        for n, values in state.items():
            mass = values[0]
            for j, x in enumerate(values):
                nxt[n][j] += (1 - p) * x
                nxt[n + 1][j] += p * x + (weights[j - 1] * mass if j else 0)
        state = nxt
    matches(1.0, fsum(u[0] for u in state.values()))
    return [fsum(v[0] * min(n, 2) for n, v in state.items())] + [
        fsum(v[j] * min(1.0, 2 / n) for n, v in state.items() if n) for j in range(1, d)
    ]


def build(family):
    path = RESULTS / family
    metadata = obj(path / "record.json")
    root = PILOT / family
    for f, h in metadata["outputs"].items():
        assert h == sha(path / (f + ".csv"))
    for f, p in dict(
        design=BASE / "protocol/BUDGET_zh.md",
        missing=ROOT / "missing/current.csv",
        archive=ROOT / "full-bank/first.csv",
        sampling=root / "selection.csv",
        check=DRAWS / family / "check.json",
        repeat=DRAWS / family / "check-repeat.json",
    ).items():
        assert metadata["inputs"][f] == sha(p)
    h = {r["program"]: int(r["strict"]) for r in rows(root / "judgments.csv")}
    states = {
        k: int(set(v) == {"P"}) for k, v in obj(DRAWS / family / "small.json").items()
    }
    store = {(r["id"], r["show"]): r for r in rows(ROOT / "full-bank/first.csv")}
    missing = {
        event(r): int(r["remaining"])
        for r in rows(ROOT / "missing/current.csv")
        if r["model"] == "S"
    }
    modes = (
        ("repeat", "omit", "input")
        if family == "fresh"
        else ("advice", "both", "both_advice")
    )
    pool = defaultdict(list)
    for r in rows(root / "selection.csv"):
        for mode in modes:
            pool[mode, event(r)].extend(r[mode + "_candidates"].split())
    assert len(pool) == 905 * len(modes)
    data = defaultdict(list)
    for r in rows(path / "visits.csv"):
        t = r["mode"]
        u = pool.pop((t, event(r)))
        assert len(u) == int(r["joint"]) and sum(h[k] for k in u) == int(r["strict"])
        assert sum(h[k] * states[k] for k in u) == int(r["intersection"])
        q = store.get((r["id"], r["show"]))
        assert int(r["archive"]) == int(q is not None)
        for f in ("strict", "intersection"):
            assert r["old_" + f] == (q[f] if q else "0")
        assert missing[event(r)] == int(r["remaining"])
        data[t].append(r)
    assert not pool
    return path, data


def audit(family="fresh"):
    path, data = build(family)
    sums = {}
    for r in rows(path / "summary.csv"):
        t, k, f = r["mode"], int(r["k"]), r["metric"]
        assert k in K
        u = r["subset"]
        content = defaultdict(list)
        for row in data[t]:
            a, g = int(row["archive"]), int(row["old_" + f])
            if (
                (u == "remaining" and not int(row["remaining"]))
                or (u == "covered" and not a)
                or (u == "absent" and a)
            ):
                continue
            j, c = int(row["joint"]), int(row[f])
            p, q, v, m = sequence(12 - j, j - c, c, k)
            for name, value in dict(
                archive_p=a,
                archive_q=g,
                draw_p=p,
                draw_q=q,
                archive_first_p=max(a, p),
                draw_first_p=max(a, p),
                archive_first_q=g if a else q,
                draw_first_q=g * (1 - p) + q,
                unsupported=p - q,
                any=v,
                positive=m,
                miss=v - q,
                overlap=g * v,
                new=v - g * v,
                old_only=g - g * v,
                oracle=max(v, g),
                gain=(a - g) * q,
                loss=g * (p - q),
            ).items():
                content[name].append(value)
        assert int(r["visits"]) == len(content["any"])
        for f1, seq in content.items():
            matches(fsum(seq), r[f1])
        if u == "all":
            sums[t, k, f] = content
    assert len(sums) == 30
    for r in rows(path / "contrasts.csv"):
        g = sums[r["mode"], int(r["k"]), r["metric"]]
        matches((fsum(g[r["left"]]) - fsum(g[r["right"]])) * 100 / 905, r["diff"])
        assert float(r["lo"]) <= float(r["hi"])
    parts = defaultdict(list)
    for key, g in sums.items():
        for i, row in enumerate(data[key[0]]):
            parts[key, int(row["step"])].append({n: v[i] for n, v in g.items()})
    totals = defaultdict(lambda: defaultdict(list))
    for r in rows(path / "steps.csv"):
        key = (r["mode"], int(r["k"]), r["metric"])
        group = parts.pop((key, int(r["step"])))
        for rule in METHODS:
            x = [
                (
                    s[rule + "_p"],
                    s[rule + "_q"],
                    s["gain"],
                    s["loss"],
                    s["archive_q"],
                    (1 - s["archive_p"]) * s["draw_q"],
                )
                for s in group
            ]
            num, passed, gain, loss, old, new = cap(x)
            matches(num, r[rule + "_matches"])
            matches(passed, r[rule + "_verified"])
            if rule == "archive_first":
                matches(gain, r["switch_gain"])
                matches(loss, r["switch_loss"])
                matches(new, r["absent_added"])
                matches(float(r["archive_verified"]) - old, r["archive_displaced"])
        for name in list(r)[4:]:
            totals[key][name].append(float(r[name]))
    assert not parts
    answer = {}
    for r in rows(path / "slots.csv"):
        t, k, f = r["mode"], int(r["k"]), r["metric"]
        for field, v in totals.pop((t, k, f)).items():
            matches(r[field], fsum(v))
        if k == 12 and f == "intersection":
            answer[t] = [round(float(r[m + "_verified"]), 4) for m in METHODS]
    assert not totals
    return answer
