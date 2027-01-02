"""Independent arithmetic checks using only Python's standard library and released tables.

No prompts, local training runs, model dependencies, CUDA or network are needed.
The checks reconstruct the principal counts, not the validity of a test oracle.
"""

import argparse
import sys
import random
import math
import json
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean

sys.path.insert(0, str(Path(__file__).resolve().parent))

from verification import (
    EARLY,
    ROOT,
    PILOT,
    rows,
    obj,
    sha,
    matches,
    total,
    group,
    fixed_inputs,
)


def early():
    panels = {}
    for filename, n, metric, key in (
        ("paired", 77, "confirmed", "pairs"),
        ("full", 214, "strict", "original"),
        ("fresh", 256, "strict", "fresh"),
    ):
        g = group(
            [r for r in rows(EARLY / (filename + ".csv")) if r["step"] == "400"], "arm"
        )
        x, y = ({(q["seed"], q["id"]): int(q[metric]) for q in g[a]} for a in "BD")
        assert len(x) == 3 * n and set(x) == set(y)
        assert {i[0] for i in x} == {"42", "142", "242"}
        diff = [y[k] - x[k] for k in x]
        reported = next(
            r
            for r in rows(EARLY / "contrasts.csv")
            if r["panel"] == key
            and r["step"] == "400"
            and r["seeds"] == "all"
            and r["metric"] == metric
        )
        matches(100 * mean(diff), reported["delta_pp"])
        panels[key] = [
            sum(x.values()),
            sum(y.values()),
            len(x),
            diff.count(-1),
            diff.count(1),
        ]
        if key == "pairs":
            assert [
                sum(int(r["confirmed"]) * int(r["initial"]) for r in g[a]) for a in "BD"
            ] == [15, 8]
            assert (
                sum(
                    float(r["pair_all"]) * 2
                    for r in g["D"]
                    if x[r["seed"], r["id"]] > y[r["seed"], r["id"]]
                )
                == 1
            )
    assert panels["pairs"][:3] == [36, 12, 231] and panels["original"][:3] == [
        134,
        141,
        642,
    ]
    assert panels["fresh"] == [122, 122, 768, 28, 28]
    return panels


def history():
    bank = {(r["id"], r["show"]): int(r["strict"]) for r in rows(ROOT / "bank.csv")}
    assert (len(bank), len({k for k, v in bank}), sum(bank.values())) == (420, 226, 269)
    out = {}
    for arm, folder in (
        ("A", "fixed-A"),
        ("S", "online-42-S"),
        ("R", "online-42-R"),
        ("T", "online-42-T"),
    ):
        path = ROOT / folder
        visits = rows(path / "events.csv")
        batches = rows(path / "batches.csv")
        matching = defaultdict(set)
        for r in visits:
            k = r["id"], r["show"]
            assert int(r["covered"]) == int(k in bank)
            if k in bank:
                matching[r["step"]].add(k)
        weights = Counter()
        for step in range(301, 401):
            targets = matching[str(step)]
            m = len(targets)
            for k in bank:
                if k in targets:
                    weights[k] += min(1, 2 / m)
                else:
                    weights[k] += max(0, 2 - m) / (len(bank) - m)
        assert len(batches) == 100 and total(batches, "groups") == 3200
        assert total(batches, "all_shown") == sum(
            total(batches, k) for k in ("all_both", "stalled", "recoverable")
        )
        assert total(batches, "stalled") == len(visits)
        allowed = sum(min(2, len(g)) for g in matching.values())
        assert total(batches, "hit_capacity") == allowed
        requested = set().union(*matching.values())
        count = sum(map(len, matching.values()))
        assert total(batches, "covered") == count
        passes = sum(bank[k] for g in matching.values() for k in g)
        matches(sum(weights.values()), 200)
        for r in rows(path / "prompt_weights.csv"):
            matches(weights[r["id"], r["show"]], r["target_expected"])
        targeted = sum(weights[k] * v for k, v in bank.items()) / 200
        gap = 100 * (targeted - mean(bank.values()))
        matches(
            gap,
            obj(path / "summary.json")["cluster_pp"]["strict"]["target_expected"]["pp"],
        )
        out[arm] = dict(
            events=len(visits),
            matching=count,
            prompts=len(requested),
            passes=passes,
            priority=allowed,
            expected_pp=round(gap, 3),
        )
        if arm == "A":
            assert [
                total(batches, k)
                for k in (
                    "all_shown",
                    "all_both",
                    "recoverable",
                    "stalled",
                    "all_direct",
                )
            ] == [2618, 875, 245, 1498, 984]
            assert (passes, count, len(requested), len({k[0] for k in requested})) == (
                128,
                363,
                126,
                85,
            )
            assert len({r["id"] for r in visits}) > 85
    assert [out[m]["priority"] for m in "ASRT"] == [186, 100, 83, 75]
    trajectories = rows(ROOT / "archive/trajectories.csv")
    assert len(trajectories) == 10 and all(
        float(r["strict_diff_pp"]) < 0 for r in trajectories
    )
    return out


def slots():
    raw = rows(PILOT / "replays.csv")
    assert len(raw) == 400
    bank = {(r["id"], r["show"]): r for r in rows(ROOT / "bank.csv")}
    elig = defaultdict(set)
    for r in rows(ROOT / "online-42-T/events.csv"):
        if int(r["covered"]):
            elig[int(r["step"])].add((r["id"], r["show"]))
    actual = defaultdict(set)
    for r in raw:
        k = r["id"], r["show"]
        actual[r["model"], int(r["step"])].add(k)
        assert all(r[m] == bank[k][m] for m in ("strict", "hidden", "tokens", "slot"))
        assert r["source_step"] == bank[k]["step"]
    result = defaultdict(Counter)
    for step in range(301, 401):
        perm = sorted((k, int(x)) for k, x in bank)
        random.Random(f"replay-v1/42/{step}").shuffle(perm)
        seq = [(k, str(x)) for k, x in perm]
        a = set(seq[:2])
        b = set(sorted(seq, key=lambda k: k not in elig[step])[:2])
        assert (a, b) == (actual["R", step], actual["T", step])
        for name, subset in [("common", a & b), ("R_only", a - b), ("T_only", b - a)]:
            for k in subset:
                result[name].update(
                    n=1, passes=int(bank[k]["strict"]), tokens=int(bank[k]["tokens"])
                )
    assert [
        (result[k]["n"], result[k]["passes"], result[k]["tokens"])
        for k in ("common", "R_only", "T_only")
    ] == [(125, 67, 27260), (75, 44, 15399), (75, 12, 28271)]
    return {k: dict(v) for k, v in result.items()}


def endpoints(panel):
    manifest = obj(PILOT / f"{panel}-manifest.json")
    assert all(sha(PILOT / k) == v for k, v in manifest["files"].items())
    data = group(rows(PILOT / (panel + ".csv")), "model")
    summ = rows(PILOT / (panel + "-summary.csv"))
    size = 214 if panel == "original" else 256
    assert set(data) == set("ASRT")
    for r in summ:
        g = data[r["model"]]
        assert len(g) == len({q["id"] for q in g}) == int(r["n"]) == size
        assert all(
            total(g, m) == int(r[m])
            for m in ["strict", "hidden", "public", "cutoff", "invalid"]
        )
        assert all(
            int(t["strict"]) == int(t["hidden"]) * int(t["public"])
            and int(t["cutoff"]) <= int(t["invalid"])
            for t in g
        )
    for r in rows(PILOT / (panel + "-contrasts.csv")):
        if r["metric"] != "strict":
            continue
        a, b = (
            {q["id"]: int(q["strict"]) for q in data[r[k]]} for k in ("left", "right")
        )
        assert set(a) == set(b)
        d = [a[k] - b[k] for k in a]
        matches(100 * mean(d), r["diff"])
        x, y = d.count(1), d.count(-1)
        assert (x, y) == (int(r["left_higher"]), int(r["right_higher"]))
        matches(
            min(
                1,
                2
                * sum(math.comb(x + y, j) for j in range(min(x, y) + 1))
                / 2 ** (x + y),
            ),
            r["exact_p"],
        )
    counts = [total(data[k], "strict") for k in "ASRT"]
    if panel == "original":
        assert counts == [38, 46, 44, 43]
    else:
        assert counts == [40, 40, 41, 42]
    return counts


def behavior():
    data = group(rows(PILOT / "behavior.csv"), "model")
    initial = {r["id"] for r in data["A"] if r["confirmed"] == "1"}
    evidence = obj(PILOT / "evidence.json")
    assert len(initial) == 25
    out = []
    for m in "ASRT":
        g = data[m]
        assert len(g) == len({r["id"] for r in g}) == 77
        for r in g:
            assert int(r["initial"]) == int(r["id"] in initial)
            if r["candidate"] == "1":
                assert evidence[r["hash"]]["state"] == r["state"]
            assert int(r["confirmed"]) == int(r["state"] == "confirmed")
        out.append(
            [
                total(g, k)
                for k in (
                    "confirmed",
                    "retained",
                    "new",
                    "literal",
                    "one_literal",
                    "unclear",
                )
            ]
        )
        if m != "A":
            assert sum(float(r["pair_all"]) for r in g if r["id"] in initial) == 0
    assert [v[0] for v in out] == [25, 13, 11, 13]
    wins = [
        (r["model"], r["id"])
        for r in rows(PILOT / "original.csv")
        if r["model"] != "A" and r["id"] in initial and int(r["strict"])
    ]
    assert wins == [("S", "test101")]
    check = obj(PILOT / "test101.json")
    assert check["expected"] == 26**2 - 25**2 and check["expected_recheck"] == [
        "wrong",
        "wrong",
    ]
    return out


def local():
    meta = obj(PILOT / "one-step-check.json")
    assert (
        meta["exact"]
        and meta["online_hash"] == meta["replay_hash"]
        and meta["max_norm_diff"] == 0
    )
    data = rows(PILOT / "one-step.csv")
    assert len(data) == 100 and len(group(data, "id")) == 49
    out = {}
    for metric in ("history", "other"):
        by = defaultdict(list)
        for r in data:
            if not r["T_" + metric]:
                continue
            a, b = (float(r[m + "_" + metric]) - float(r[m + "_wrong"]) for m in "TR")
            by[r["step"]].append(a - b)
        x = [mean(v) for v in by.values()]
        match = next(
            r
            for r in rows(PILOT / "one-step-summary.csv")
            if r["metric"] == metric + "_gap"
            and r["unit"] == "step"
            and r["left"] + r["right"] == "TR"
        )
        matches(mean(x), match["mean"])
        assert len(x) == int(match["n"]) and sum(t > 0 for t in x) == int(
            match["positive"]
        )
        out[metric] = [len(x), sum(t > 0 for t in x), round(mean(x), 8)]
    assert out["history"][:2] == [66, 52] and out["other"][:2] == [44, 33]
    return out


def draws():
    root = PILOT / "resample"
    proof = obj(root / "trajectory.json")
    assert (
        proof["exact"]
        and proof["online_hash"] == proof["restored_hash"]
        and len(proof["steps"]) == 100
    )
    data = rows(root / "observations.csv")
    assert (
        len(data) == 905
        and len(group(data, "id")) == 213
        and total(data, "covered") == 127
    )
    grades = {r["program"]: r for r in rows(root / "judgments.csv")}
    assert obj(root / "pair-recheck.json")["counts"]["joint_changes"] == 0
    assert not obj(root / "recheck.json")["changed"]
    result = []
    for p in ["archive_", "repeat_", "omit_"]:
        for r in data:
            tags = r[p + "candidates"].split()
            assert r[p + "first"] == next(iter(tags), "")
            assert int(r[p + "strict"]) == int(
                bool(tags) and int(grades[tags[0]]["strict"])
            )
            assert int(r[p + "any_strict"]) == int(
                any(int(grades[h]["strict"]) for h in tags)
            )
        result.append(
            [total(data, p + m) for m in ("joint", "strict", "any_strict", "expanded")]
        )
    assert result == [[127, 31, 31, 23], [40, 7, 8, 6], [42, 16, 17, 10]]
    return result


def constructed_history():
    path = ROOT / "legal"
    counts = fixed_inputs(path / "all")
    assert len(counts) == 85 and sum(counts.values()) == 981
    checks = rows(path / "checks.csv")
    choices = rows(path / "choices.csv")
    assert checks == rows(path / "checks-repeat.csv") and choices == rows(
        path / "choices-repeat.csv"
    )
    assert (
        len(checks) == 126
        and len(choices) == 574
        and len(group(choices, "program")) == 538
    )
    by = defaultdict(list)
    for r in choices:
        assert len(r["statuses"]) == counts[r["id"]]
        assert int(r["small"]) == int(set(r["statuses"]) == {"P"})
        assert int(r["intersection"]) == int(r["strict"]) * int(r["small"])
        by[r["id"], r["show"]].append(r)
    weighted = Counter()
    for r in checks:
        candidates = by[r["id"], r["show"]]
        first = min(candidates, key=lambda c: (int(c["step"]), int(c["slot"])))
        assert (
            first["first"] == "1"
            and total(candidates, "first") == 1
            and all(
                first[k] == r[k]
                for k in ("program", "statuses", "strict", "small", "public", "visits")
            )
        )
        for m in ("strict", "small", "public_small", "intersection"):
            weighted[m] += int(first[m]) * int(r["visits"])
    assert [
        total(checks, k)
        for k in ("visits", "strict", "small", "public_small", "intersection")
    ] == [363, 47, 57, 54, 42]
    assert [
        weighted[k] for k in ("strict", "small", "public_small", "intersection")
    ] == [128, 159, 149, 114]
    assert sum(any(t["strict"] == "1" for t in g) for g in by.values()) == 50
    local_data = rows(PILOT / "small/local.csv")
    assert len(local_data) == 98 and total(local_data, "small") == 33
    for r in local_data:
        t = by[r["id"], r["show"]][0]
        assert r["small"] == t["small"] and r["program"] == t["program"]
        assert int(r["small"]) or "W" in t["statuses"]
    return dict(weighted)


def development():
    out = {}
    for panel, n, tests in (("original", 214, 727), ("supplement", 256, 829)):
        path = ROOT / "development" / panel
        counts = fixed_inputs(path)
        assert sum(counts.values()) == tests
        checks = {r["program"]: r for r in rows(path / "checks.csv")}
        assert rows(path / "checks.csv") == rows(path / "checks-repeat.csv")
        assert (
            sum(len(q["status"]) for q in checks.values())
            == obj(path / "repeat.json")["cases"]
        )
        prior = {
            (r["model"], r["seed"], r["id"]): r
            for stage in ["early", "pilot"]
            for r in rows(ROOT / f"upstream/expanded-{stage}.csv")
            if r["panel"] == panel
        }
        data = rows(path / "programs.csv")
        assert len(prior) == len(data) == 10 * n
        for r in data:
            q = prior[r["model"], r["seed"], r["id"]]
            h = r["program"]
            assert bool(h) == bool(int(r["original"])) and q["strict"] == r["original"]
            if h:
                assert h == q["program"] and checks[h]["id"] == r["id"]
                status = checks[h]["status"]
                assert len(status) == counts[r["id"]]
                assert int(r["wrong"]) == int("W" in status) and int(
                    r["timeout"]
                ) == int("T" in status)
                assert int(r["constructed"]) == int(set(status) <= {"P"})
            elif int(r["constructed"]):
                raise AssertionError("An originally failing program was credited.")
            assert q["expanded"] == r["expanded"]
            assert int(r["intersection"]) == int(r["expanded"]) * int(r["constructed"])
        groups = group(data, "model")
        out[panel] = {
            m: [
                total(groups[m], metric)
                for metric in ("original", "constructed", "expanded", "intersection")
            ]
            for m in "ASRTBD"
        }
    assert [v[3] for v in out["original"].values()] == [35, 36, 37, 37, 116, 121]
    assert [v[3] for v in out["supplement"].values()] == [38, 37, 38, 37, 111, 114]
    return out


def earlier():
    root = PILOT / "earlier"
    a, b = rows(root / "answers.csv"), rows(root / "answers-repeat.csv")
    assert len(a) == 4851 and len(group(a, "model")) == 21
    assert len({r["program"] for r in a if r["program"]}) == 3302
    initial = {
        r["id"]
        for r in rows(PILOT / "behavior.csv")
        if r["model"] == "A" and r["confirmed"] == "1"
    }
    ever = set()
    earlier = set()
    other = set()
    changes = Counter()
    models = {"initial-0", "matched-100", "matched-200"}
    for x, y in zip(a, b, strict=True):
        assert all(x[k] == y[k] for k in x if k != "status")
        assert x["old"] == x["passed"] and x["old_valid"] == x["valid"]
        assert x["passed"] == str(int(set(x["status"]) == {"P"}))
        assert x["initial"] == str(int(x["id"] in initial))
        if x != y:
            assert x["passed"] == "0" and any(
                p == q == "W" for p, q in zip(x["status"], y["status"], strict=True)
            )
            changes[x["id"]] += 1
        if not int(x["passed"]):
            continue
        if int(x["initial"]):
            ever.add(x["id"])
            if x["model"] in models:
                earlier.add((x["id"], x["model"], x["version"]))
        elif x["model"] in models:
            other.add(x["id"])
    assert (
        len(other) == 23
        and earlier == {("test80", "matched-200", "0")}
        and ever == {"test80", "test101"}
    )
    assert changes == {"test26": 7, "test180": 2}
    runs = obj(root / "test80.json")["outcomes"]
    assert all(r["stable"] and r["small"] == "P" * 29 for r in runs)
    assert [r["original"].count("P") for r in runs] == [13, 10, 13]
    return dict(
        ancestors=[len(earlier), len(other)],
        any_checkpoints=sorted(ever),
        status_changes=dict(changes),
    )


def verify(partial=False):
    assert __debug__, "Run without optimization so all checks execute"
    from verification.training import comparisons, probes
    from verification.tracked import copied, game, matched
    from verification.paths import paths
    from verification.partial import partial as fraction_test
    from verification.controls import controls, training
    from verification.credit import matched as credit
    from verification.resampling import reconstruct
    from verification.gaps import sources
    from verification.rare import audit as rare_checks
    from verification.recovery import audit as recovery_checks
    from verification.resources import audit as resource_checks
    from verification.reach import audit as recovery_delivery
    from verification.direction import (
        audit as advantage_changes,
        local as advantage_steps,
    )
    from verification.scoring_step import audit as scoring_steps, display
    from verification.budget import audit as draw_budget
    from verification.archives import (
        contest_history,
        cf_retrieval,
        cf_effects,
        screening,
    )
    from verification.assignment import incremental, reuse, timing, substring

    checks = {
        "early": early,
        "comparison": comparisons,
        "probes": probes,
        "copied_training": copied,
        "training_controls": matched,
        "observed_history": paths,
        "partial_credit": fraction_test,
        "game": game,
        "archive_windows": contest_history,
        "cf_selection": cf_retrieval,
        "cf_endpoints": cf_effects,
        "screening": screening,
        "training-42": lambda: training(42),
        "scoring-42": controls,
        "credit-42": lambda: credit(42),
        "coefficient": advantage_changes,
        "coefficient_update": advantage_steps,
        "scoring_steps": scoring_steps,
        "display": display,
        "incremental": incremental,
        "reuse": reuse,
        "timing": timing,
        "substring": substring,
        "history": history,
        "slots": slots,
        "original": lambda: endpoints("original"),
        "behavior": behavior,
        "local": local,
        "resample": draws,
        "resample_base": lambda: reconstruct("base"),
        "resample_fresh": lambda: reconstruct("fresh"),
        "candidate_budget": draw_budget,
        "gaps": sources,
        "scale": rare_checks,
        "recovery_scale": recovery_checks,
        "resource_sensitivity": resource_checks,
        "recovery_delivery": recovery_delivery,
        "constructed_history": constructed_history,
        "development": development,
        "earlier": earlier,
    }
    if not partial or (PILOT / "supplement-manifest.json").exists():
        checks["supplement"] = lambda: endpoints("supplement")
    report = {name: checker() for name, checker in checks.items()}
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--partial", action="store_true")
    opts = parser.parse_args()
    for name, result in verify(opts.partial).items():
        print(name, json.dumps(result, ensure_ascii=False))
    print("Released tables verified.")
