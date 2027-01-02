"""Independently reconstruct the slot interventions on the two actual replay paths."""

from collections import defaultdict, Counter
import hashlib
import json
from math import isfinite, fsum
from statistics import median, mean
from . import (
    ROOT,
    BASE,
    PILOT,
    sha,
    obj,
    rows,
    line_items,
    matches,
    prompt,
    validated_csv,
)

PATH = ROOT / "slot-step"
SPEC = BASE / "protocol/slot-step-42.json"
CELLS = ("both", "none", "only0", "only1", "swap")
ARMS = "RT"


def inventory():
    plan = obj(SPEC)
    assert plan["protocol"] == sha(BASE / "protocol/SLOT_STEP_zh.md")
    assert plan["plan"] == sha(BASE / "protocol/01-s42.json")
    assert all(h == sha(BASE / f) for f, h in plan["scripts"].items())
    starting = {
        prompt(r): r
        for r in validated_csv(ROOT / "train-small/probe/ASRT")
        if r["model"] == "A"
    }
    bank = {prompt(r): r for r in rows(ROOT / "full-bank/first.csv")}
    eligible = {prompt(r): r for r in plan["eligibility"]}
    assert len(starting) == 800 and len(eligible) == 420 and set(eligible) == set(bank)
    slots = defaultdict(list)
    for r in rows(PILOT / "replays.csv"):
        slots[r["model"], int(r["step"])].append(prompt(r))
    assert len(slots) == 200 and all(len(set(z)) == len(z) == 2 for z in slots.values())
    index = {}
    for r in rows(PATH / "items.csv"):
        i, k = int(r["step"]), prompt(r)
        order = "".join(a for a in ARMS if k in slots[a, i])
        assert order and r["partition"] == (
            "common" if order == "RT" else order + "_only"
        )
        assert all(r[f] == str(v) for f, v in eligible[k].items())
        a, h = starting[k], bank[k]
        assert int(a["length"]) == int(r["n_a"])
        assert int(a["same_code"]) == int(r["alternative"] == "same")
        for fld, src in (("strict", "strict"), ("verified", "intersection")):
            assert r["baseline_" + fld] == a[src] and r["history_" + fld] == h[src]
        if eligible[k]["alternative"] == "ok":
            names = (("neither", "baseline_wins"), ("history_wins", "both_pass"))
            assert r["quality"] == names[int(h["intersection"])][int(a["intersection"])]
        else:
            assert r["quality"] == "missing"
        index[i, k] = r
    assert len(index) == 275
    steps = {i: len(set(slots["R", i]) | set(slots["T", i])) for i in range(301, 401)}
    assert sum(n > 2 for n in steps.values()) == 53
    for a in ARMS:
        n = Counter(index[i, k]["alternative"] for i in steps for k in slots[a, i])
        assert all(plan["stats"][a][t] == v for t, v in n.items())
    return plan, slots, index


def scores(d, idx, rec):
    yes = rec["alternative"] == "ok"
    values = {}
    for a, b in d["values"].items():
        z = b[idx]
        assert (z["alternative"] is not None) == yes
        assert all(isfinite(x) and x <= 0 for seq in z.values() if seq for x in seq)
        for j, name in enumerate(("own", "other", "specific")):

            def side(t):
                return t[j] if j < 2 else t[0] - t[1]

            h = side(z["history"])
            values[name, "history", a] = h
            if not yes:
                continue
            x = side(z["alternative"])
            values[name, "alternative", a] = x
            values[name, "gap", a] = h - x
            for m, f in (("toward_pass", "verified"), ("toward_strict", "strict")):
                values[name, m, a] = (h - x) * (
                    int(rec["history_" + f]) - int(rec["baseline_" + f])
                )
    return values


def vectors(arm, base):
    path = PATH / arm
    plan, slots, index = base
    check = obj(path / "verified.json")
    rollouts = obj(PILOT / "training-check.json")["batch_hashes"][arm]
    assert check["manifest"] == sha(SPEC) and check["arm"] == arm and check["exact"]
    assert all(sha(path / f) == v for f, v in check["outputs"].items())
    raw = line_items(path / "logprobs.jsonl")
    costs = {(int(r["step"]), r["cell"]): r for r in rows(path / "cost.csv")}
    truth = {
        int(r["step"]): r for r in rows(PILOT / "training.csv") if r["model"] == arm
    }
    assert len(rollouts) == len(check["steps"]) == len(raw) == 100 and len(costs) == 500
    out = {}
    for i, d in enumerate(raw, 301):
        assert d["manifest"] == sha(SPEC) and d["batch"] == rollouts[i - 301]
        assert d["step"] == i and d["arm"] == arm
        encoded = (
            json.dumps(d, indent=2, ensure_ascii=False, sort_keys=True, allow_nan=False)
            + "\n"
        )
        assert hashlib.sha256(encoded.encode()).hexdigest() == check["steps"][i - 301]
        other = "T" if arm == "R" else "R"
        items = [prompt(r) for r in d["specs"]]
        assert items[:2] == slots[arm, i] and set(items) == set(
            slots[arm, i] + slots[other, i]
        )
        assert len(items) == len(set(items))
        assert d["cells"] == dict(
            none=[],
            both=[0, 1],
            only0=[0],
            only1=[1],
            swap=[items.index(q) for q in slots[other, i]],
        )
        assert set(d["values"]) == {"pre", *CELLS} and set(d["stats"]) == set(CELLS)
        if len(items) == 2:
            assert d["values"]["swap"] == d["values"]["both"]
        for cell, ix in d["cells"].items():
            u = costs.pop((i, cell))
            v = d["stats"][cell]
            assert v["active"] == int(u["active"]) == 4 * int(truth[i]["active"])
            assert (
                int(u["updated"]) == int(v["updated"]) == int(bool(ix or v["active"]))
            )
            assert int(u["clipped"]) == int(v["norm"] > 1)
            matches(u["norm"], v["norm"])
            if cell == "both":
                matches(v["norm"], truth[i]["grad_norm"])
            assert v["replay_nll"] == [-d["values"]["pre"][j]["history"][0] for j in ix]
            if not v["updated"]:
                assert d["values"][cell] == d["values"]["pre"]
        for j, k in enumerate(items):
            ref = index[i, k]
            assert all(ref[f] == str(v) for f, v in d["specs"][j].items())
            out[i, j] = ref, scores(d, j, ref)
    assert len(out) == 275 and not costs
    return out


def endpoints(raw, i, m):
    v = {"priority": (raw["both"] - raw["swap"]) * (1 if m == "T" else -1)}
    if i < 2:
        direct = raw["both"] - raw["only" + str(1 - i)]
        solo = raw["only" + str(i)] - raw["none"]
        v.update(
            direct=direct,
            solo=solo,
            average=(direct + solo) / 2,
            interaction=direct - solo,
            full_pre=raw["both"] - raw["pre"],
            full_none=raw["both"] - raw["none"],
        )
    return v


def group_key(r):
    return r["group"], r["estimand"], r["display"], r["metric"]


def audit(arm):
    path = PATH / arm
    observations = vectors(arm, inventory())
    series = defaultdict(lambda: defaultdict(list))
    for r in rows(path / "measurements.csv"):
        step, i = int(r["step"]), int(r["position"])
        record, values = observations[step, i]
        assert r["arm"] == arm and all(v == r[k] for k, v in record.items())
        raw = {a: values.pop((r["display"], r["metric"], a)) for a in ("pre", *CELLS)}
        for a, x in raw.items():
            matches(x, r[a])
        effects = endpoints(raw, i, arm)
        for a, y in effects.items():
            matches(y, r[a])
            labels = ["all"]
            if r["tree_different"] == "True":
                labels.append("syntax")
            if a in ("priority", "direct"):
                labels.append(record["partition"])
                if record["quality"] != "missing":
                    labels.append(record["quality"])
            for label in labels:
                series[label, a, r["display"], r["metric"]][step].append(y)
    assert all(not values for _, values in observations.values())
    expected = {(k, i) for k, g in series.items() for i in g}
    for r in rows(path / "steps.csv"):
        k = group_key(r)
        i = int(r["step"])
        assert r["arm"] == arm
        expected.remove((k, i))
        v = series[k][i]
        matches(mean(v), r["mean"])
        matches(fsum(v), r["total"])
        assert int(r["n"]) == len(v)
    assert not expected
    windows = [(301, 400)] + [(i, i + 24) for i in range(301, 401, 25)]
    expected = {
        (k, a, b)
        for k, g in series.items()
        for a, b in windows
        if (b - a == 99 or (k[0] == "all" and k[1] in ("priority", "direct")))
        and any(a <= i <= b for i in g)
    }
    result = {}
    for r in rows(path / "summary.csv"):
        a, b = int(r["start"]), int(r["end"])
        k = group_key(r)
        expected.remove((k, a, b))
        g = [p for i, p in series[k].items() if a <= i <= b]
        vals = [x for t in g for x in t]
        means = [mean(t) for t in g]
        assert r["arm"] == arm and all(isfinite(x) for x in vals)
        for f, v in dict(
            eligible_steps=len(g),
            items=len(vals),
            mean=mean(means),
            median=median(means),
            positive=sum(v > 0 for v in means),
            negative=sum(v < 0 for v in means),
            zero=means.count(0),
            slot_mean=mean(vals),
            total_per_scheduled_step=fsum(vals) / (b - a + 1),
            mean_zero_if_empty=fsum(means) / (b - a + 1),
            slot_positive=sum(v > 0 for v in vals),
            slot_negative=sum(v < 0 for v in vals),
        ).items():
            matches(v, r[f])
        if b - a == 99 and k[:3] == ("all", "direct", "own"):
            result[k[-1]] = [len(vals), len(means), round(mean(means), 8)]
    assert not expected
    return result
