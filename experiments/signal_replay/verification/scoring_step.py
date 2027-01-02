"""Audit same-state policy contrasts from score vectors, including zero-gradient visits."""

from collections import Counter, defaultdict
import hashlib
import json
import math
from statistics import mean, median
from . import ROOT, BASE, PILOT, obj, rows, sha, line_items, matches

DEST = ROOT / "scoring-step"
PLAN = BASE / "protocol/scoring-step-42.json"
CELLS = ("before", "W", "U", "M", "S")
REPLAY = ("R", "T")
TEMPS = (1.0, 0.75)


def group_key(r):
    return int(r["step"]), r["id"], int(r["show"]) if str(r["show"]) else None


def load_basis():
    plan = obj(PLAN)
    for name, value in plan["scripts"].items():
        assert sha(BASE / name) == value
    assert sha(PLAN.with_name("SCORING_STEP_zh.md")) == plan["protocol"]
    assert sha(PILOT / "behavior.csv") == plan["behavior"]
    assert sha(PILOT / "one-step-check.json") == plan["fork"]
    assert sha(PLAN.with_name("01-s42.json")) == plan["plan"]
    assert (
        tuple(plan["temperatures"]) == TEMPS and tuple(plan["conditions"]) == CELLS[1:]
    )
    prompts = {(r["id"], int(r["show"])): r for r in rows(ROOT / "full-bank/first.csv")}
    fixed = {
        r["id"]
        for r in rows(PILOT / "behavior.csv")
        if r["model"] == "A" and int(r["confirmed"])
    }
    hits = {group_key(r): r for r in rows(PILOT / "one-step.csv")}
    stalled = {group_key(r): r for r in rows(ROOT / "online-42-S/events.csv")}
    assert (len(prompts), len(fixed), len(hits), len(stalled)) == (420, 25, 100, 905)
    sizes = {
        r["id"]: int(r["small"])
        for r in rows(ROOT / "train-small/comparisons/inputs.csv")
    }
    ten = {r["program"]: r["extra"] for r in rows(ROOT / "comparisons/AS/checks.csv")}
    small = {
        r["program"]: r["small"]
        for r in rows(ROOT / "train-small/comparisons/AS/checks.csv")
    }
    assert set(ten) == set(small)
    labels = defaultdict(lambda: defaultdict(list))
    for r in rows(ROOT / "comparisons/AS/answers.csv"):
        if r["model"] != "S":
            continue
        h = r["program"]
        g = labels[group_key(r)]
        assert int(r["slot"]) == len(g["shown"])
        g["shown"].append(int(r["shown"]))
        g["joint"].append(int(r["joint"]))
        g["ten"].append(int(ten.get(h) == "P" * 10))
        if (n := sizes[r["id"]]) > 0:
            g["small"].append(int(small.get(h) == "P" * n))
            g["intersection"].append(g["ten"][-1] * g["small"][-1])
    train = {
        int(r["step"]): r for r in rows(PILOT / "training.csv") if r["model"] == "S"
    }
    assert len(labels) == 3200 and len(train) == 100
    return prompts, fixed, hits, stalled, labels, train


def verify_vectors(z, basis):
    prompts, fixed, hits, stalled, groups, training = basis
    i, specs = z["step"], z["specs"]
    assert set(z) == {
        "source",
        "manifest",
        "step",
        "copies",
        "values",
        "specs",
        "stats",
    }
    assert z["manifest"] == sha(PLAN)
    n = Counter(q["kind"] for q in specs)
    active = {
        "W": n["lost"] + n["same"] + n["reordered"],
        "M": n["same"] + n["reordered"],
    }
    active["U"] = active["W"] + n["gained"]
    active["S"] = active["M"] + n["gained"]
    selected = {k for k in hits if k[0] == i}
    if selected:
        active.update(R=active["S"], T=active["S"])
    assert set(z["stats"]) == set(active)
    assert set(z["copies"]) == set(z["values"]) == {"before", *active}
    out = {}
    for arm, st in z["stats"].items():
        assert st["active"] == 4 * active[arm]
        assert st["updated"] == bool(active[arm] or arm in REPLAY)
        assert len(st["replay_nll"]) == 2 * (arm in REPLAY)
        assert math.isfinite(st["norm"]) and st["norm"] >= 0
        if not st["updated"]:
            for k in ("values", "copies"):
                assert z[k][arm] == z[k]["before"]
    for a, b in (("W", "U"), ("M", "S"), ("W", "M"), ("U", "S")):
        equivalent = (
            not n["gained"]
            if a + b in ("WU", "MS")
            else not (n["lost"] or n["reordered"])
        )
        if equivalent:
            for k in ("stats", "copies", "values"):
                assert z[k][a] == z[k][b]
    matches(training[i]["grad_norm"], z["stats"]["S"]["norm"])
    assert active["S"] == int(training[i]["active"])
    for a, v in z["copies"].items():
        assert set(v) == fixed and len(z["values"][a]) == len(specs)
        for name, (x, y, u, w) in v.items():
            assert all(math.isfinite(t) and t <= 0 for t in (x, y, u, w))
            for metric, value in [
                ("display_match", ((x - u) + (w - y)) / 2),
                ("own_pair", (x + w) / 2),
            ]:
                out.setdefault(((i, name, None), 1.0, metric), {})[a] = value
    observed = set()
    for j, q in enumerate(specs):
        k = (i, q["id"], q["show"])
        assert k in groups and k not in observed
        observed.add(k)
        g = groups[k]
        for f in ("shown", "joint"):
            assert g[f] == q[f]
        assert all(u <= v for u, v in zip(q["joint"], q["shown"], strict=True))
        assert (q["kind"] == "tie_rejected") == (k in stalled)
        hist = k in stalled and k[1:] in prompts
        assert q["history"] == hist
        if k in selected:
            assert hist
        for a, arr in z["values"].items():
            if a in REPLAY and k not in selected:
                assert arr[j] == []
                continue
            assert len(arr[j]) == 4 + int(hist)
            assert all(
                len(pair) == 2 and all(math.isfinite(t) and t <= 0 for t in pair)
                for pair in arr[j]
            )
            for t, scores in zip(TEMPS, zip(*arr[j], strict=True), strict=True):
                if k in stalled:
                    mu = mean(scores[:4])
                    out.setdefault((k, t, "current"), {})[a] = mu
                    if hist:
                        out.setdefault((k, t, "historical"), {})[a] = scores[-1]
                        out.setdefault((k, t, "historical_gap"), {})[a] = (
                            scores[-1] - mu
                        )
                        if k in selected and t == 1 and a in ("before", "S", "R", "T"):
                            prefix = "pre" if a == "before" else a
                            matches(hits[k][prefix + "_history"], scores[-1])
                            matches(hits[k][prefix + "_wrong"], mu)
                else:
                    for f, v in g.items():
                        if 0 < sum(v) < 4:
                            hi = [u for u, y in zip(scores, v, strict=True) if y]
                            lo = [u for u, y in zip(scores, v, strict=True) if not y]
                            out.setdefault((k, t, f + "_gap"), {})[a] = mean(hi) - mean(
                                lo
                            )
    assert selected <= observed
    return out


def effects(x, is_dev):
    s, w, u, m = (x[k] for k in "SWUM")
    delta = {a + "-pre": t - x["before"] for a, t in x.items() if a != "before"}
    for a, b in ("SW", "UW", "SM", "MW", "SU", "UM"):
        delta[a + "-" + b] = x[a] - x[b]
    delta.update(
        full=((u - w) + (s - m)) / 2,
        other=((m - w) + (s - u)) / 2,
        interaction=w - u - m + s,
    )
    if "T" in x:
        delta.update({"T-R": x["T"] - x["R"], "T-S": x["T"] - s, "R-S": x["R"] - s})
    elif is_dev:
        delta["T-R"] = 0.0
    return delta


def tags(r):
    result = {"all"}
    if r["kind"] == "tie_rejected":
        result.add("four_literals" if int(r["four_literals"]) else "other_programs")
        if int(r["archive"]):
            result.add("covered")
            for f in ("prior_strict", "prior_small", "prior_verified"):
                result.add(f + "_" + r[f])
            if int(r["selected"]):
                result.add("selected")
        else:
            result.add("uncovered")
    if r["kind"] == "dev_copy":
        result.add("selected_steps" if int(r["selected"]) else "no_priority")
    return result


def statskey(r):
    return r["kind"], r["subset"], r["metric"], float(r["temp"]), r["contrast"]


def audit():
    basis = load_basis()
    archive, fixed, hits, stalled = basis[:4]
    trigger = {k[0] for k in hits}
    meta = obj(DEST / "verified.json")
    assert meta["manifest"] == sha(PLAN) and meta["exact"]
    assert meta["raw"] == obj(PILOT / "one-step-check.json")["online_hash"]
    for f, h in meta["results"].items():
        assert sha(DEST / (f + (".jsonl" if f == "logprobs" else ".csv"))) == h
    answers = obj(ROOT / "comparisons/AS/selection.json")["batches"]["S"]
    assert answers == obj(PILOT / "training-check.json")["batch_hashes"]["S"]
    table = {}
    kinds = {}
    updates = {}
    previous = None
    log = line_items(DEST / "logprobs.jsonl")
    assert len(log) == len(answers) == len(meta["steps"]) == 100
    for i, z in enumerate(log, 301):
        assert z["step"] == i and z["source"] == answers[i - 301]
        data = (
            json.dumps(z, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False)
            + "\n"
        )
        assert hashlib.sha256(data.encode()).hexdigest() == meta["steps"][i - 301]
        if previous is not None:
            assert z["copies"]["before"] == previous
        previous = z["copies"]["S"]
        table.update(verify_vectors(z, basis))
        updates.update({(i, a): st for a, st in z["stats"].items()})
        kinds.update({(i, q["id"], q["show"]): q["kind"] for q in z["specs"]})
    masks = {
        group_key(r): r
        for r in rows(ROOT / "coefficient/masks.csv")
        if r["model"] == "S"
    }
    valid = {
        k: v["kind"]
        for k, v in masks.items()
        if v["kind"] not in ("zero_display", "tie_accepted")
    }
    assert kinds == valid
    counts = Counter(kinds.values())
    counts.update(
        prior_steps=len(trigger),
        prior_hits=len(hits),
        history=sum(k[1:] in archive for k in stalled),
    )
    assert dict(counts) == meta["counts"]
    for r in rows(DEST / "updates.csv"):
        a = updates.pop((int(r["step"]), r["arm"]))
        for f in ("active", "updated", "norm"):
            matches(a[f], r[f])
    assert not updates
    for r in rows(ROOT / "coefficient/local.csv"):
        k = group_key(r)
        mask = masks[k]
        z = log[k[0] - 301]
        j = next(
            n for n, q in enumerate(z["specs"]) if q["id"] == k[1] and q["show"] == k[2]
        )
        t = TEMPS.index(float(r["temperature"]))
        for a in CELLS:
            seq = [q[t] for q in z["values"][a][j]]
            for v, f in enumerate(("other", "valid")):
                xs = [
                    x
                    for x, b, c in zip(
                        seq, mask["joint"], mask[r["metric"]], strict=True
                    )
                    if int(b) and int(c) == v
                ]
                matches(mean(xs), r[a + "_" + f])
    detail = defaultdict(lambda: defaultdict(list))
    per_task = defaultdict(list)
    for r in rows(DEST / "visits.csv"):
        k = group_key(r)
        temp = float(r["temp"])
        x = table.pop((k, temp, r["metric"]))
        for a in (*CELLS, *REPLAY):
            if a in x:
                matches(x[a], r[a])
            else:
                assert r[a] == ""
        copied = k[2] is None
        assert r["kind"] == ("dev_copy" if copied else kinds[k])
        if copied:
            assert k[1] in fixed and int(r["selected"]) == (k[0] in trigger)
        else:
            assert int(r["selected"]) == (k in hits)
            assert int(r["archive"]) == (k in stalled and k[1:] in archive)
            if k in stalled:
                assert int(r["four_literals"]) == (int(stalled[k]["direct"]) == 4)
                if int(r["archive"]):
                    old = archive[k[1:]]
                    for u, v in (
                        ("strict", "strict"),
                        ("small", "small"),
                        ("intersection", "verified"),
                    ):
                        assert old[u] == r["prior_" + v]
        for c, v in effects(x, copied).items():
            for t in tags(r):
                restricted = c[0] in "RT" and not (copied and c == "T-R")
                if restricted and t != ("selected_steps" if copied else "selected"):
                    continue
                key = (r["kind"], t, r["metric"], temp, c)
                detail[key][k[0]].append(v)
                if copied and t != "no_priority":
                    per_task[key, k[1]].append(v)
    assert not table
    pending = {(k, i) for k in detail for i in detail[k]}
    for r in rows(DEST / "steps.csv"):
        k, i = statskey(r), int(r["step"])
        pending.remove((k, i))
        xs = detail[k][i]
        assert int(r["n"]) == len(xs)
        matches(mean(xs), r["delta"])
    assert not pending
    windows = [(301, 400)] + [(a, a + 24) for a in range(301, 401, 25)]
    pending = {
        (k, a, b)
        for k in detail
        for a, b in windows
        if any(a <= i <= b for i in detail[k])
    }
    main = {}
    for r in rows(DEST / "summary.csv"):
        k = statskey(r)
        a, b = int(r["start"]), int(r["end"])
        pending.remove((k, a, b))
        parts = [s for i, s in detail[k].items() if a <= i <= b]
        mus = [mean(x) for x in parts]
        values = [t for s in parts for t in s]
        for f, value in dict(
            steps=len(parts),
            visits=len(values),
            mean=mean(mus),
            median=median(mus),
            by_visit=mean(values),
            positive=sum(v > 0 for v in mus),
            negative=sum(v < 0 for v in mus),
            zero=mus.count(0),
        ).items():
            matches(value, r[f])
        if (a, b) == (301, 400) and k[1] == "all" and k[3] == 1 and k[4] == "S-W":
            main[k[0] + "_" + k[2]] = [len(mus), len(values), round(mean(mus), 8)]
    assert not pending
    for r in rows(DEST / "dev.csv"):
        x = per_task.pop((statskey(r), r["id"]))
        assert int(r["steps"]) == len(x)
        matches(mean(x), r["mean"])
    assert not per_task
    return main


def display():
    """Trace the one realized S path from the crossed log probabilities."""
    base = DEST / "display"
    identity = obj(base / "identity.json")
    assert sha(PILOT / "behavior.csv") == identity["panel"]
    assert sha(DEST / "verified.json") == identity["scores"]
    assert all(sha(base / (k + ".csv")) == v for k, v in identity["tables"].items())
    before = {}
    trajectory = {}
    for z in line_items(DEST / "logprobs.jsonl"):
        for label, i in (("before", z["step"] - 1), ("S", z["step"])):
            for name, (a, b, c, d) in z["copies"][label].items():
                matched, crossed = (a + d) / 2, (b + c) / 2
                entry = dict(
                    matched=matched, crossed=crossed, difference=matched - crossed
                )
                if i == 300:
                    before[name] = entry
                if (name, i) in trajectory:
                    assert entry == trajectory[name, i]
                trajectory[name, i] = entry
    assert len(trajectory) == 2525
    labels = {(r["model"], r["id"]): r for r in rows(PILOT / "behavior.csv")}
    seen = set()

    def check_label(name, r):
        assert labels["S", name]["confirmed"] == r["retained"]
        assert labels["S", name]["both_valid"] == r["valid"]
        assert labels["A", name]["literal"] == r["literal"]
        assert labels["A", name]["confirmed"] == "1"

    for r in rows(base / "path.csv"):
        q, i = r["id"], int(r["step"])
        check_label(q, r)
        for f, v in trajectory[q, i].items():
            matches(v, r[f])
        seen.add((q, i))
    assert seen == set(trajectory) and len(before) == 25
    values = defaultdict(list)
    for r in rows(base / "questions.csv"):
        q = r["id"]
        check_label(q, r)
        tags = ["all", "initial_literal" if int(r["literal"]) else "initial_other"]
        tags.append("retained" if int(r["retained"]) else "lost")
        if int(r["valid"]) and not int(r["retained"]):
            tags.append("lost_valid")
        for f, v in before.pop(q).items():
            end = trajectory[q, 400][f]
            matches(v, r[f + "_300"])
            matches(end, r[f + "_400"])
            matches(end - v, r[f + "_change"])
            for t in tags:
                values[t, f].append((v, end))
    assert not before
    result = {}
    for r in rows(base / "summary.csv"):
        name = r["subset"], r["metric"]
        pairs = values.pop(name)
        x = [b - a for a, b in pairs]
        for f, v in dict(
            tasks=len(x),
            before=mean(t[0] for t in pairs),
            after=mean(t[1] for t in pairs),
            diff=mean(x),
            median=median(x),
            positive=sum(u > 0 for u in x),
            negative=sum(u < 0 for u in x),
        ).items():
            matches(v, r[f])
        if name[0] == "all" or name[1] == "difference":
            result["_".join(name)] = [len(x), int(r["positive"]), round(mean(x), 6)]
    assert not values and result["all_difference"][:2] == [25, 19]
    assert result["lost_difference"][:2] == [13, 10] and result["all_matched"][:2] == [
        25,
        0,
    ]
    return result
