"""Independently recover which correct samples earned credit under each scoring rule."""

from collections import defaultdict
from itertools import groupby
from statistics import mean, stdev
from . import BASE, ROOT, prompt, rows, obj, sha, total, group, matches, validated_csv
from .training import small_cases

PAIR_NAMES = (
    "paired",
    "same_source",
    "same_step",
    "same_source_step",
    "after_first",
    "end_source",
)
STATES = ("no_pass", "shown_credit", "missed", "tied")


def answers(seed):
    path = ROOT / f"credit/{seed}"
    plan = obj(path / "frozen.json")
    assert plan["seed"] == seed and plan["plan"] == sha(BASE / "protocol/CREDIT_zh.md")
    assert plan["training"] == sha(ROOT / f"factorial-{seed}/training.json")
    assert plan["answers"] == sha(path / "answers.csv")
    assert plan["small"] == sha(ROOT / "train-small/frozen.json") and plan[
        "base"
    ] == sha(ROOT / "comparisons/inputs.csv")
    report = obj(path / "report.json")
    assert all(sha(ROOT / f) == h for f, h in report["inputs"].items())
    assert all(sha(path / f) == h for f, h in report["outputs"].items())
    sizes = small_cases()[0]
    public = {r["id"]: int(r["public"]) for r in rows(ROOT / "comparisons/inputs.csv")}
    log = None
    for suffix in ("", "-repeat"):
        name = "checks" + suffix
        meta = obj(path / f"{name}.json")
        assert meta["frozen"] == sha(path / "frozen.json")
        assert meta["checks"] == sha(path / f"{name}.csv")
        obs = {r["program"]: r for r in rows(path / f"{name}.csv")}
        assert len(obs) == plan["identities"]
        for r in obs.values():
            k = r["id"]
            strict = r["public"] == "P" * public[k] and r["extra"] == "P" * 10
            assert strict == int(r["strict"])
            assert (strict and r["small"] == "P" * sizes[k]) == int(r["intersection"])
        if log is None:
            log = obs
        else:
            assert log.keys() == obs.keys()
            assert sorted(k for k in log if log[k] != obs[k]) == meta["different"]
    x = rows(path / "answers.csv")
    assert len(x) == 25600 and {r["program"] for r in x if r["program"]} == set(log)
    samples = defaultdict(list)
    for (a, t, j), it in groupby(x, lambda r: (r["model"], int(r["step"]), r["group"])):
        g = list(it)
        assert len(g) == 4 and [int(r["slot"]) for r in g] == list(range(4))
        assert len({prompt(r) for r in g}) == 1
        reward = [int(r["shown"] if a == "W" else r["joint"]) for r in g]
        active = total(g, "shown") < 4
        added = not active and total(g, "joint") < 4
        for r, y in zip(g, reward, strict=True):
            matches((y - mean(reward)) / (stdev(reward) + 1e-6), r["advantage"])
            assert int(r["joint"]) == int(bool(r["program"])) <= int(r["shown"])
            h = r["program"]
            if h:
                assert r["id"] == log[h]["id"]
                samples[a, prompt(r)].append((h, t, active, added))
    return samples, log


def matched(seed):
    path = ROOT / f"credit/{seed}"
    sample, log = answers(seed)
    where = ROOT / "train-small/probe"
    start = {prompt(r): r for r in validated_csv(where / "ASRT") if r["model"] == "A"}
    if seed == 42:
        chosen = validated_csv(where / "ASRT") + validated_csv(where / "WUM")
    else:
        chosen = validated_csv(where / f"s{seed}/SWUM")
    end = {(r["model"], prompt(r)): r for r in chosen if r["model"] in "WS"}
    sets = {r["id"]: r for r in rows(ROOT / "tracked/controls/paths.csv")}
    assert len(start) == 800 and len(end) == 1600
    grouped = {}
    for unit, n, table in (("prompt", 800, "prompts"), ("question", 400, "questions")):
        values = group(rows(path / f"{table}.csv"), "metric")
        for f, sub in values.items():
            assert len(sub) == n
            for z in sub:
                k = z["id"]
                assert (
                    z["risk"] == sets[k]["risk"]
                    and z["initial"] == sets[k]["confirmed"]
                )
                keys = [prompt(z)] if unit == "prompt" else [(k, 0), (k, 1)]
                assert int(z["A"]) == max(int(start[q][f]) for q in keys)
                masks = {}
                for a in "WS":
                    assert int(z[a]) == max(int(end[a, q][f]) for q in keys)
                    records = [
                        (q, u) for q in keys for u in sample[a, q] if int(log[u[0]][f])
                    ]
                    positives = sum(
                        sh or (a == "S" and gain) for q, (h, t, sh, gain) in records
                    )
                    assert len(records) == int(z[a + "_answers"])
                    assert (positives > 0) == int(
                        z[a + "_positive"]
                    ) and positives == int(z[a + "_positive_answers"])
                    assert bool(records) == int(z[a + "_sample"])
                    masks[a] = {(q, h, t) for q, (h, t, sh, gain) in records if gain}
                    assert int(z[a + "_gain"]) == bool(masks[a])
                assert (
                    z["outcome"]
                    == {"00": "neither", "10": "W_only", "01": "S_only", "11": "both"}[
                        z["W"] + z["S"]
                    ]
                )
                state = (
                    "shown_credit"
                    if int(z["W_positive"])
                    else "missed"
                    if masks["W"]
                    else "tied"
                    if int(z["W_sample"])
                    else "no_pass"
                )
                assert z["state"] == state
                w, s = masks["W"], masks["S"]
                equal = {(q, h) for q, h, t in w} & {(q, h) for q, h, t in s}
                same_t = {(q, t) for q, h, t in w} & {(q, t) for q, h, t in s}
                both = {q for q, h, t in w} & {q for q, h, t in s}
                flags = [
                    bool(both),
                    bool(equal),
                    bool(same_t),
                    bool(w & s),
                    any(t > 301 for q, h, t in w & s),
                    any(h == end["S", q]["program"] for q, h in equal),
                ]
                assert flags == [int(z[v]) for v in PAIR_NAMES]
            grouped[unit, f] = sub
    summary = rows(path / "summary.csv")
    assert len(summary) == 80
    result = {}
    for r in summary:
        select = {
            "all": {},
            "initial": {"initial": "1"},
            "start_fail": {"A": "0"},
            "screened": {"risk": "0"},
        }[r["subset"]]
        if r["outcome"] != "all":
            select["outcome"] = r["outcome"]
        sub = [
            z
            for z in grouped[r["unit"], r["metric"]]
            if all(z[f] == v for f, v in select.items())
        ]
        assert len(sub) == int(r["n"]) and len({v["id"] for v in sub}) == int(
            r["tasks"]
        )
        for f in set(r) & set(grouped["prompt", "strict"][0]) - {"metric", "outcome"}:
            assert total(sub, f) == int(r[f])
        for state in STATES:
            t = [z for z in sub if z["state"] == state]
            assert len(t) == int(r[state]) and total(t, "S") - total(t, "W") == int(
                r["net_" + state]
            )
        if r["unit"] == "prompt" and r["subset"] == "all" and r["outcome"] == "S_only":
            result[r["metric"]] = [
                int(r[f])
                for f in ("n", *STATES, "S_positive", "paired", "same_source_step")
            ]
    if seed == 42:
        assert result["intersection"] == [70, 17, 25, 20, 8, 55, 19, 4]
    return result
