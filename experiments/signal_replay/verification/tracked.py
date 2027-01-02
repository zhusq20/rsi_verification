"""Reproduce copying and outcome counts from the two separate training displays."""

from collections import Counter, defaultdict
from . import (
    BASE,
    ROOT,
    PILOT,
    rows,
    obj,
    sha,
    group,
    prompt,
    total,
    matches,
    validated_csv,
)

TRACK = ROOT / "tracked"
PROBE = ROOT / "train-small/probe"


def confirmed(e):
    """Reconstruct the original literal-output intervention rules."""
    if e["state"] != "confirmed":
        assert e["state"] in ("unclear", "excluded")
        return 0
    assert len(e["results"]) == 2
    for side in e["results"]:
        assert side["confirmed"] and side["repeat"] == [["pass", "wrong"]] * 2
        assert "extra" in side
        if "disabled" in side:
            assert side["disabled"] == "wrong" and side["marker"] == ["pass", "wrong"]
        else:
            assert (
                side["marker"] == ["pass", "pass"]
                and side["same"] == side["extra_same"] == "pass"
            )
    return 1


def training_pairs(seed, arms):
    folder = TRACK / f"s{seed}-{arms}"
    manifest = obj(folder / "manifest.json")
    assert manifest["design"] == sha(BASE / "protocol/TRACKED_zh.md")
    assert all(sha(folder / n) == h for n, h in manifest["files"].items())
    origin = PROBE / arms if seed == 42 else PROBE / f"s{seed}" / arms
    assert manifest["scores"] == sha(origin / "scores.csv")
    pairs = rows(folder / "pairs.csv")
    data = {(r["model"], r["id"], int(r["show"])): r for r in validated_csv(origin)}
    assert len(pairs) == 400 * len(arms) and len(data) == len(pairs) * 2
    audit = obj(folder / "evidence.json")
    assert set(audit) == {r["hash"] for r in pairs if r["hash"]}
    records = defaultdict(dict)
    for r in pairs:
        m, k = r["model"], r["id"]
        assert k not in records[m] and int(r["seed"]) == seed and m in arms
        answers = [data.pop((m, k, j)) for j in range(2)]
        tests = [a["tests"] for a in answers]
        eligible = [t[:1] == "P" and t[1] != "P" and set(t[2:]) - {"P"} for t in tests]
        assert bool(r["hash"]) == all(eligible) == bool(int(r["candidate"]))
        if all(eligible):
            e = audit[r["hash"]]
            assert r["state"] == e["state"] and int(r["confirmed"]) == confirmed(e)
        else:
            assert r["state"] == "none" and int(r["confirmed"]) == 0
        literals = sum(
            int(t["literal"]) for t, f in zip(answers, eligible, strict=True) if f
        )
        assert int(r["literal_one"]) == int(literals == 1)
        assert int(r["literal_both"]) == int(literals == 2)
        assert int(r["direct"]) == int(literals == 2 and r["state"] == "confirmed")
        for f in (
            "strict",
            "joint",
            "intersection",
            "small",
            "invalid",
            "cutoff",
            "same_code",
        ):
            s = total(answers, f)
            assert int(r["any_" + f]) == int(s > 0) and int(r["both_" + f]) == int(
                s == 2
            )
        records[m][k] = r
    assert not data
    return records


def copied():
    by = training_pairs(42, "ASRT")
    subset = {k for k, r in by["A"].items() if r["state"] == "confirmed"}
    assert len(subset) == 138 and total(by["A"].values(), "direct") == 117
    assert not total([by["A"][k] for k in subset], "any_joint")
    first = {prompt(r): r for r in rows(ROOT / "full-bank/first.csv")}
    bank = {k for k, j in first}
    passes = {k for (k, j), r in first.items() if int(r["intersection"])}
    any_pass = {
        r["id"]
        for r in rows(ROOT / "full-bank/audit.csv")
        if int(r["best_intersection"])
    }
    layers = [
        len(subset - bank),
        len((bank & subset) - passes),
        len(subset & passes),
        len(subset & any_pass),
    ]
    assert layers == [96, 29, 13, 14]
    actual = rows(PILOT / "replays.csv")
    path = {r["id"]: r for r in rows(TRACK / "pilot/paths.csv")}
    assert {k for k, r in path.items() if int(r["confirmed"])} == subset
    for arm in ("R", "T", "priority"):
        uses = [
            r
            for r in actual
            if (
                r["model"] == "T" and r["hit"] == "True"
                if arm == "priority"
                else r["model"] == arm
            )
        ]
        counts = Counter(r["id"] for r in uses)
        good = Counter(r["id"] for r in uses if int(first[prompt(r)]["intersection"]))
        for k, r in path.items():
            assert counts[k] == int(r[arm + "_slots"]) and good[k] == int(
                r[arm + "_pass"]
            )
        if arm == "priority":
            chosen = [sum(x[k] for k in subset) for x in (counts, good)]
            assert (
                len(uses) == 75 and chosen == [47, 6] and len(subset & good.keys()) == 5
            )
    transitions = {}
    reached = {}
    for m in "SRT":
        c = Counter()
        reached[m] = set()
        for k in subset:
            r = by[m][k]
            if int(r["any_intersection"]):
                reached[m].add(k)
                c["two" if int(r["both_intersection"]) else "one"] += 1
            elif int(r["confirmed"]):
                c["confirmed"] += 1
            elif int(r["any_invalid"]):
                c["invalid"] += 1
            else:
                c["valid_fail"] += 1
        transitions[m] = [
            c[x] for x in ("confirmed", "valid_fail", "invalid", "one", "two")
        ]
        assert sum(transitions[m]) == 138
    assert transitions == dict(
        S=[59, 58, 10, 4, 7], R=[50, 52, 27, 0, 9], T=[46, 57, 26, 2, 7]
    )
    assert reached["R"] == reached["T"] < reached["S"] <= (passes & subset)
    for r in rows(TRACK / "pilot/effects.csv"):
        if r["group"] != "initial":
            continue
        m, n = r["model"].split("-")
        diff = [int(by[m][k][r["metric"]]) - int(by[n][k][r["metric"]]) for k in subset]
        matches(sum(diff) * 100 / len(subset), r["pp"])
        assert diff.count(1) == int(r["positive"]) and diff.count(-1) == int(
            r["negative"]
        )
    return dict(
        initial=len(subset), layers=layers, partition=transitions, priority=chosen
    )


def game():
    folder = TRACK / "game"
    manifest = obj(folder / "summary.json")
    assert manifest["source"] == sha(BASE / "game_trace.py")
    for f in ("path", "endpoints"):
        assert manifest[f] == sha(folder / (f + ".csv"))
    assert manifest["replays"] == sha(PILOT / "replays.csv")
    assert not any(r["id"] == "train3360" for r in rows(PILOT / "replays.csv"))
    path = group(rows(folder / "path.csv"), "model")
    same = {}
    for m in "WSRT":
        by = group(path[m], "step")
        assert len(by) == 8 and len(path[m]) == 32
        g = by["308"]
        assert total(g, "joint") == 1 and total(g, "shown") == 4
        (good,) = [r for r in g if int(r["joint"])]
        same[m] = good["program"]
        assert (
            int(good["same_tree"])
            and abs(float(good["advantage"]) - (0 if m == "W" else 1.5)) < 1e-4
        )
    assert len(set(same.values())) == 1
    counts = []
    for m in "WS":
        end = [r for r in path[m] if int(r["step"]) >= 352]
        assert len(end) == 16
        counts.append(total(end, "joint"))
    assert counts == [0, 16]
    results = [r for r in rows(folder / "endpoints.csv") if r["model"] in "SRT"]
    assert len(results) == total(results, "same_tree") == 6
    states = Counter(
        "Alice" if (b - a) % 2 == 0 else "Borys"
        for n in range(2, 101)
        for a in range(1, n)
        for b in range(a + 1, n + 1)
    )
    assert states == manifest["all_legal"] and sum(states.values()) == 166650
    return dict(end=counts, states=dict(states))


def resolution(z):
    if int(z["any_intersection"]):
        return "two" if int(z["both_intersection"]) else "one"
    if int(z["confirmed"]):
        return "copy"
    return "invalid" if int(z["any_invalid"]) else "other"


def matched(stage="controls"):
    """Rebuild cohorts, paired contrasts, and the outcomes lost from W to S."""
    path = TRACK / stage
    manifest = obj(path / "report.json")
    assert manifest["design"] == sha(BASE / "protocol/TRACKED_zh.md")
    assert all(sha(ROOT / n) == h for n, h in manifest["files"].items())
    assert all(sha(path / n) == h for n, h in manifest["tables"].items())
    seeds = [42] if stage == "controls" else [42, 142, 242]
    records = {42: {**training_pairs(42, "ASRT"), **training_pairs(42, "WUM")}}
    for seed in seeds[1:]:
        records[seed] = training_pairs(seed, "SWUM")
    trace = {r["id"]: r for r in rows(path / "paths.csv")}
    a = records[42]["A"]
    assert len(trace) == 400 and trace.keys() == a.keys()
    for k, t in trace.items():
        assert all(t[f] == a[k][f] for f in ("direct", "confirmed", "unclear"))

    def subset(field):
        return {k for k, r in trace.items() if int(r[field])}

    init = subset("confirmed")
    first = subset("intersection")
    best = subset("best_intersection")
    archived = subset("archive")
    groups = dict(
        all=set(a),
        initial=init,
        other=a.keys() - init,
        initial_direct=subset("direct"),
        initial_screened=init - subset("risk"),
        initial_or_unclear=init | subset("unclear"),
        initial_first=init & first,
        initial_other_history=init & (archived - first),
        initial_absent=init - archived,
        initial_any_history_pass=init & best,
        initial_no_history_pass=init - best,
    )
    assert len(first & init) == 13 and len(init) == 138
    seen = set()
    for r in rows(path / "summary.csv"):
        arm = r["model"]
        seed = int(r["seed"])
        members = groups[r["group"]]
        source = [records[seed][arm][k] for k in members]
        assert len(members) == int(r["tasks"])
        for f in set(source[0]) & set(r) - {"model", "seed"}:
            assert int(r[f]) == total(source, f)
        partition = Counter(map(resolution, source))
        for f, tag in zip(
            (
                "confirmed",
                "unconfirmed_valid_no_pass",
                "invalid_no_pass",
                "one_pass",
                "both_intersection",
            ),
            ("copy", "other", "invalid", "one", "two"),
            strict=True,
        ):
            assert int(r[f]) == partition[tag]
        seen.add((r["group"], seed, arm))
    assert seen == {(g, s, m) for s in seeds for m in records[s] for g in groups}
    for r in rows(path / "effects.csv"):
        ms = r["model"].split("-")
        ss = list(map(int, r["seeds"].split("/")))
        diff = []
        for k in groups[r["group"]]:
            x, y = [sum(int(records[s][m][k][r["metric"]]) for s in ss) for m in ms]
            diff.append((x - y) / len(ss))
        matches(sum(diff), r["differences"])
        matches(sum(diff) * 100 / len(diff), r["pp"])
        assert sum(v > 0 for v in diff) == int(r["positive"])
        assert sum(v < 0 for v in diff) == int(r["negative"])
    report = {}
    for seed in seeds:
        by = records[seed]
        lost = {
            k
            for k in init
            if int(by["W"][k]["confirmed"]) and not int(by["S"][k]["confirmed"])
        }
        other = {k for k in lost if resolution(by["S"][k]) == "other"}
        sdir = PROBE / "ASRT" if seed == 42 else PROBE / f"s{seed}" / "SWUM"
        tests = group(
            [r for r in validated_csv(sdir) if r["model"] == "S" and r["id"] in other],
            "id",
        )
        assert tests.keys() == other
        clean = 0
        wrong = 0
        for rs in tests.values():
            assert (
                len(rs) == 2 and total(rs, "invalid") == total(rs, "intersection") == 0
            )
            codes = [r["tests"] + r["statuses"] for r in rs]
            clean += all(set(c) <= set("PW") for c in codes)
            wrong += all("W" in c for c in codes)
        table = dict(
            total=len(lost),
            answered=sum(int(by["S"][k]["any_intersection"]) for k in lost),
            invalid=sum(resolution(by["S"][k]) == "invalid" for k in lost),
            other=len(other),
            both_ran=clean,
            both_wrong=wrong,
            unclear=sum(int(by["S"][k]["unclear"]) for k in other),
        )
        assert sum(table[k] for k in ("answered", "invalid", "other")) == len(lost)
        report[seed] = table
    assert report[42] == dict(
        total=73,
        answered=10,
        invalid=9,
        other=54,
        both_ran=39,
        both_wrong=51,
        unclear=9,
    )
    return report
