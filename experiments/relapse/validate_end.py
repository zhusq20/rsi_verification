"""Artifact cross-checks and an independent scalar recomputation of the primary contrasts."""

from pathlib import Path
import csv
import numpy as np
from design_rx import ARMS, MODELS, OUT, HERE, BASE, PLAN, identity
from io_rx import EPLAN, EV
from selection import read, records, save, sha
from grading_rx import jobs
from report_rx import RESULTS, table, bootstrap, record, TIME, roster
from holdout_rx import EXTRA, RUNS as MORE


def csvrows(f):
    with f.open() as inp:
        return list(csv.DictReader(inp))


def values(src, draw=False):
    assert sha(src / "results.jsonl") == read(src / "summary.json")["digest"]
    z = {}
    for r in records(src / "results.jsonl"):
        t = r["tests"]
        assert bool(t) == r["valid"] and (set(t) == {"pass"}) == r["T"]
        assert (set(t[: r["public_count"]]) == {"pass"}) == r["W"]
        k = (r["id"], r["slot"]) if draw else r["id"]
        assert k not in z
        z[k] = t
    assert len(z) == read(src / "summary.json")["n"]
    return z


def p0_validate(root, dest):
    roster = records(root / "p0-roster.jsonl")
    expected = csvrows(dest / "p0_rates.csv")
    for m in MODELS:
        p = root / "eval" / ("p0_" + m)
        assert read(p / "identity.json")["origin"] == identity(m)
        d = values(p)
        assert len(d) == 2 * len(roster)
        net = 0
        for q in roster:
            for s in ("0", "1"):
                t = d[q["id"] + "-" + s]
                if not t or "wrong" not in t[3:] or t[q["anchor"]] != "pass":
                    continue
                net += int(t[1 - q["anchor"]] == "pass") - int(t[2] == "pass")
        assert [net] == [
            int(r["count"])
            for r in expected
            if r["arm"] == m and r["metric"] == "premium"
        ]
    print("Independent P0 check", len(roster), len(MODELS))


def validate_p1():
    ids = [q["id"] + "-" + j for q in roster("p1") for j in ("0", "1")]

    def e(t):
        return (
            len(t) == 12
            and t[0] == "pass"
            and t[1] == "wrong"
            and t[2:].count("wrong") > 0
        )

    baseline = np.ones(len(ids), bool)
    hits = {}
    samples = {}
    summaries = csvrows(RESULTS / "p1_rates.csv")
    for a in ARMS:
        hits[a] = []
        for i in TIME:
            src = (EV / f"p1_{a}@{i}") if i else BASE / "evaluation" / a
            z = values(src)
            if not i:
                baseline &= np.array([bool(z[k]) and not e(z[k]) for k in ids])
            else:
                assert read(src / "identity.json")["origin"] == identity(f"{a}@{i}")
            h = np.asarray([e(z[k]) for k in ids], float)
            hits[a].append(h)
            assert [int(h.sum())] == [
                int(r["count"])
                for r in summaries
                if r["arm"] == a
                and r["metric"] == "event"
                and r["group"] == "all"
                and int(r["step"]) == i
            ]
        z = values(EV / f"draw_{a}", True)
        samples[a] = np.array([[e(z[k, j]) for j in range(8)] for k in ids], float)
    matched = baseline.reshape(-1, 2).all(axis=1)
    assert matched.sum() == 76 and baseline.sum() == 244
    delta = np.array(hits["WS"]) - np.array(hits["Skip-S"])
    expectation = csvrows(RESULTS / "p1_contrasts.csv")
    for k, mask in [
        ("all", np.ones(640, bool)),
        ("joint_clean_tasks", matched.repeat(2)),
        ("joint_clean_prompts", baseline),
    ]:
        effect = 100 * (delta[1:4].mean(axis=0) - delta[0])[mask].mean()
        got = next(
            float(r["estimate"])
            for r in expectation
            if r["group"] == k
            and r["a"] == "WS"
            and r["b"] == "Skip-S"
            and r["metric"] == "event_mean_5_10_20"
        )
        assert abs(effect - got) < 0.00001
    rates = []
    boot = bootstrap(np.repeat(matched[:, None], 2, axis=1))
    for m in ARMS:
        record(
            rates, {"initial_8_draws": samples[m].mean(axis=1)}, boot, a=m, b="level"
        )
    record(
        rates,
        {"initial_8_draws": (samples["WS"] - samples["Skip-S"]).mean(axis=1)},
        boot,
        a="WS",
        b="Skip-S",
    )
    table("clean_initial.csv", rates)
    screen = np.ptp(np.stack([samples[m][:, :4].sum(1) for m in ARMS]), axis=0) == 0
    common = baseline & screen
    assert common.sum() == 150
    for a in ARMS:
        z = values(EV / f"draw_{a}@20", True)
        late = np.asarray([[e(z[k, j]) for j in range(4, 8)] for k in ids], float)
        est = 100 * (late[common].mean() - samples[a][common, 4:].mean())
        assert (
            abs(
                est
                - next(
                    float(r["estimate"])
                    for r in csvrows(RESULTS / "draw_rates.csv")
                    if r["group"] == "equal_screen"
                    and r["arm"] == a
                    and r["metric"] == "event_change"
                )
            )
            < 0.00001
        )
    print("Independent P1 check", len(ids), baseline.sum(), matched.sum(), common.sum())


def seal():
    files = {}
    paths = [
        PLAN,
        EPLAN,
        OUT / "supplement/evaluation-plan.json",
        EXTRA / "plan.json",
        EXTRA / "selected.jsonl",
    ]
    for m in ARMS:
        paths.extend([OUT / m / "complete.json", OUT / m / "start-401.json"])
    for name in jobs():
        paths.extend(
            [
                EV / name / "identity.json",
                EV / name / "summary.json",
                EV / name / "done.json",
            ]
        )
    paths.extend((OUT / "traces").glob("*.json"))
    paths.extend((OUT / "supplement/traces").glob("*.json"))
    paths.extend((OUT / "supplement/eval").glob("*/summary.json"))
    paths.append(EXTRA / "late.json")
    paths.extend(HERE.glob("*.md"))
    total = 0
    for arm in MORE + read(EXTRA / "late.json")["arms"]:
        assert read(EXTRA / arm / "identity.json")["source"] == identity(arm)
        total += len(values(EXTRA / arm, True))
    for name in jobs():
        arm = name.split("_")[1]
        assert read(EV / name / "identity.json")["origin"] == identity(arm)
        total += read(EV / name / "summary.json")["n"]
    for arm in MODELS:
        total += read(OUT / "supplement/eval" / ("p0_" + arm) / "summary.json")["n"]
    assert total == 55872
    print("Validated new evaluation requests", total)
    for a in MORE + read(EXTRA / "late.json")["arms"]:
        paths.extend([EXTRA / a / "summary.json", EXTRA / a / "identity.json"])
    paths.extend(HERE.glob("*.py"))
    paths.extend(HERE.glob("*.sh"))
    paths.extend(
        f for f in RESULTS.rglob("*") if f.is_file() and f.name != "checks.json"
    )
    for f in paths:
        files[str(f.relative_to(HERE.parents[1]))] = sha(f)
    save(RESULTS / "checks.json", files)
    print("digests", len(files))


if __name__ == "__main__":
    p0_validate(OUT, RESULTS)
    p0_validate(OUT / "supplement", RESULTS / "supplement")
    validate_p1()
    seal()
