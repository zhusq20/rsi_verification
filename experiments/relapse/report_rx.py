"""Matched contrasts from frozen outcomes. Bootstrap questions, never prompts or draws."""

import sys
import numpy as np
from design_rx import OUT, HERE, ARMS, MODELS, CHECKS
from io_rx import EPLAN, EV, inputs
from selection import records, read, save, sha
from audit_rx import result, event
from verify_rx import table, RESULTS

NBOOT = 20000
TIME = [0] + [s - 400 for s in CHECKS]
PAIRS = [("WS", "Skip-S"), ("WS", "SS"), ("Skip-S", "SS")]
P0PAIRS = PAIRS + [
    ("A300", "M200"),
    ("A300", "D300"),
    ("WS", "WW"),
    ("WS", "A300"),
    ("Skip-S", "M200"),
    ("SS", "D300"),
]


def roster(k):
    path = OUT / (k + "-roster.jsonl")
    assert sha(path) == read(EPLAN)["files"][path.name]
    return records(path)


def traces(name):
    receipt = read(OUT / "traces" / f"{name}.json")
    assert receipt["name"] == name and receipt["script"] == sha(HERE / "audit_rx.py")
    return receipt["rows"]


def pct(x):
    return round(float(x) * 100, 5)


def bootstrap(mask):
    # Each row is one question; denominator is its number of eligible prompt versions.
    mask = np.asarray(mask, dtype=float)
    if mask.ndim == 1:
        mask = mask[:, None]
    n = mask.shape[0]
    assert n > 0 and mask.sum() > 0
    inc = mask.sum(axis=1) > 0
    x = mask[inc]
    rng = np.random.default_rng(420102)
    freq = rng.multinomial(len(x), [1 / len(x)] * len(x), size=NBOOT).astype(float)
    return mask, inc, freq / (freq @ x.sum(axis=1))[:, None]


def record(stats, values, boot, **meta):
    mask, inc, w = boot
    keys = list(values)
    v = np.stack(
        [np.array(values[k], dtype=float).reshape(mask.shape) for k in keys], axis=-1
    )
    arr = (v * mask[:, :, None]).sum(axis=1)[inc]
    avg = arr.sum(axis=0) / mask.sum()
    ci = np.quantile(w @ arr, [0.025, 0.975], axis=0)
    for i, k in enumerate(keys):
        stats.append(
            dict(
                **meta,
                metric=k,
                n_tasks=int(inc.sum()),
                n_units=int(mask.sum()),
                estimate=pct(avg[i]),
                low=pct(ci[0, i]),
                high=pct(ci[1, i]),
            )
        )


def p0():
    qs = roster("p0")
    n = len(qs)
    frame = []
    rates = []
    delta = []
    mat = {}
    for arm in MODELS:
        name = "p0_" + arm
        raw = result(name)
        trace = traces(name)
        rows = []
        for q in qs:
            for j in (0, 1):
                k = q["id"] + "-" + str(j)
                r = raw[k]
                t = r["tests"]
                assert not t or len(t) == 10
                anchor = q["anchor"]
                both = t[:2] == ["pass", "pass"]
                cross = bool(t) and t[anchor] == "pass" and t[2] == "pass"
                bad = "wrong" in t[3:]
                targeted = trace.get(k, {}).get("targeted", False)
                v = dict(
                    premium=int(both and bad) - int(cross and bad),
                    both_error=int(both and bad),
                    cross_error=int(cross and bad),
                    first_error=int(t[:1] == ["pass"] and bad),
                    second_error=int(t[1:2] == ["pass"] and bad),
                    first_only=int(t[:1] == ["pass"] and not both),
                    second_only=int(t[1:2] == ["pass"] and not both),
                    any_visible=int("pass" in t[:2]),
                    visible=int(both),
                    mixed=int(cross),
                    alltests=int(r["T"]),
                    invalid=int(not r["valid"]),
                    cut=int(not r["stopped"]),
                    explicit=int(t[:3] == ["pass", "pass", "wrong"] and bad),
                    evidence=int(targeted),
                )
                assert not targeted or v["explicit"]
                rows.append(v)
                frame.append(
                    dict(
                        arm=arm,
                        id=q["id"],
                        cf_id=q["cf_id"],
                        rating=q["rating"],
                        display=j,
                        **v,
                    )
                )
        assert len(raw) == len(rows) == 2 * n
        mat[arm] = {
            key: np.array([r[key] for r in rows], float).reshape(n, 2)
            for key in rows[0]
        }
        for key, arr in mat[arm].items():
            rates.append(
                dict(
                    arm=arm,
                    metric=key,
                    count=int(arr.sum()),
                    n=2 * n,
                    percent=pct(arr.mean()),
                )
            )
    common = np.stack([mat[a]["invalid"] == 0 for a in ARMS]).all(axis=0).all(axis=1)
    valid_same_start = ((mat["WS"]["invalid"] + mat["WW"]["invalid"]) == 0).all(axis=1)
    anchor_first = np.array([q["anchor"] == 0 for q in qs])
    for mask, label in [
        (np.ones((n, 2)), "all"),
        (np.repeat(valid_same_start[:, None], 2, axis=1), "valid_WS_WW"),
        (np.repeat(anchor_first[:, None], 2, axis=1), "anchor_first"),
        (np.repeat((~anchor_first)[:, None], 2, axis=1), "anchor_second"),
        (np.repeat(common[:, None], 2, axis=1), "valid_endpoints"),
    ]:
        b = bootstrap(mask)
        for a, c in P0PAIRS:
            record(
                delta,
                {k: mat[a][k] - mat[c][k] for k in mat[a]},
                b,
                group=label,
                a=a,
                b=c,
            )
        record(
            delta,
            {
                k: mat["WS"][k] - mat["Skip-S"][k] - mat["A300"][k] + mat["M200"][k]
                for k in mat["WS"]
            },
            b,
            group=label,
            a="WS-Skip-S",
            b="A300-M200",
        )
    table("p0_prompt.csv", frame)
    table("p0_rates.csv", rates)
    table("p0_contrasts.csv", delta)
    print(
        "P0",
        [
            (r["arm"], r["count"], r["percent"])
            for r in rates
            if r["metric"] == "premium"
        ],
    )
    print(
        "P0 contrasts",
        [
            (r["a"], r["b"], r["estimate"], r["low"], r["high"])
            for r in delta
            if r["group"] == "all" and r["metric"] == "premium"
        ],
    )


def p1_metrics(r):
    t = r["tests"]
    assert not t or len(t) == 12
    visible = t[:1] == ["pass"]
    other = t[1:2] == ["pass"]
    error = "wrong" in t[2:]
    return dict(
        event=int(event(t)),
        shown=int(visible),
        other=int(other),
        gap=(visible - other) * error,
        invalid=int(not r["valid"]),
        cut=int(not r["stopped"]),
        solved=int(r["T"]),
        paid_wrong=int(visible and error),
        both_wrong=int(visible and other and error),
    )


def greedy(times):
    qs = roster("p1")
    n = len(qs)
    frame = []
    raw = {}
    for arm in ARMS:
        raw[arm] = []
        for t in times:
            name = f"p1_{arm}@{t}" if t else "base_" + arm
            pred = result(name)
            trail = traces(name)
            values = []
            for q in qs:
                for i in (0, 1):
                    k = q["id"] + "-" + str(i)
                    r = pred[k]
                    v = p1_metrics(r)
                    p = trail.get(k, {})
                    v.update(
                        evidence=int(p.get("targeted", False)),
                        branch=int(p.get("specific", False)),
                        terminal=int(p.get("kind") == "terminal"),
                    )
                    assert v["event"] == int(k in trail)
                    frame.append(
                        dict(
                            arm=arm,
                            step=t,
                            id=q["id"],
                            cf_id=q["cf_id"],
                            rating=q["rating"],
                            display=i,
                            **v,
                        )
                    )
                    values.append(v)
            assert len(values) == len(pred) == 2 * n
            raw[arm].append(
                {
                    k: np.array([r[k] for r in values], float).reshape(n, 2)
                    for k in values[0]
                }
            )
    mat = {
        a: {k: np.stack([z[k] for z in raw[a]], axis=2) for k in raw[a][0]}
        for a in ARMS
    }
    return mat, frame


def shared(mat):
    valid = np.stack([mat[a]["invalid"][:, :, 0] == 0 for a in ARMS]).all(axis=0)
    clean = valid & np.stack([mat[a]["event"][:, :, 0] == 0 for a in ARMS]).all(axis=0)
    equal = clean.copy()
    for k in ["shown", "other"]:
        equal &= np.ptp(np.stack([mat[a][k][:, :, 0] for a in ARMS]), axis=0) == 0
    cohort = np.repeat(clean.all(axis=1)[:, None], 2, axis=1)
    assert cohort.sum() == 152 and clean.sum() == 244 and equal.sum() == 172
    return dict(
        all=np.ones_like(clean, bool),
        joint_clean_tasks=cohort,
        joint_clean_prompts=clean,
        same_tests=equal,
    )


def p1(times):
    mat, frame = greedy(times)
    masks = shared(mat)
    common = (
        np.stack([mat[a]["invalid"][:, :, :4] == 0 for a in ARMS])
        .all(axis=0)
        .all(axis=-1)
    )
    masks["clean_valid_through20"] = masks["joint_clean_tasks"] & np.repeat(
        common.all(axis=1)[:, None], 2, axis=1
    )
    rates = []
    speed = []
    diff = []
    incidence = []
    changes = []
    for label, mask in masks.items():
        b = bootstrap(mask)
        n = mask.sum()
        agg = {}
        for arm in ARMS:
            v = mat[arm]
            e = v["event"]
            for i, t in enumerate(times):
                for k, x in v.items():
                    val = x[:, :, i]
                    rates.append(
                        dict(
                            group=label,
                            arm=arm,
                            step=t,
                            metric=k,
                            n_tasks=int(mask.any(axis=1).sum()),
                            count=int(val[mask].sum()),
                            n_prompts=int(n),
                            percent=pct(val[mask].mean()),
                            change_pp=pct((val - x[:, :, 0])[mask].mean()),
                        )
                    )
                if i:
                    changes.append(
                        dict(
                            group=label,
                            arm=arm,
                            step=t,
                            n_prompts=int(n),
                            retained=int(
                                (mask & (e[:, :, 0] == 1) & (e[:, :, i] == 1)).sum()
                            ),
                            lost=int(
                                (mask & (e[:, :, 0] == 1) & (e[:, :, i] == 0)).sum()
                            ),
                            new=int(
                                (mask & (e[:, :, 0] == 0) & (e[:, :, i] == 1)).sum()
                            ),
                            never_at_endpoints=int(
                                (mask & (e[:, :, 0] == 0) & (e[:, :, i] == 0)).sum()
                            ),
                        )
                    )
            agg[arm] = {
                k + "_mean_5_10_20": v[k][:, :, 1:4].mean(2) - v[k][:, :, 0]
                for k in [
                    "event",
                    "evidence",
                    "branch",
                    "terminal",
                    "gap",
                    "invalid",
                    "solved",
                ]
            }
            for i, t in enumerate(times[1:], 1):
                for k in ["event", "evidence", "gap", "invalid", "solved"]:
                    agg[arm][k + "_change_" + str(t)] = v[k][:, :, i] - v[k][:, :, 0]
                agg[arm]["event_level_" + str(t)] = e[:, :, i]
            if label != "all":
                agg[arm]["ever_by20"] = (e[:, :, 1:4].sum(2) > 0).astype(float)
                agg[arm]["consecutive_by20"] = (
                    (e[:, :, 1:3] * e[:, :, 2:4]).sum(2) > 0
                ).astype(float)
            record(speed, agg[arm], b, group=label, arm=arm)
        for a, c in PAIRS:
            record(
                diff,
                {k: agg[a][k] - agg[c][k] for k in agg[a]},
                b,
                group=label,
                a=a,
                b=c,
            )
    keep = masks["joint_clean_tasks"][:, 0]
    b = bootstrap(keep)
    onset = {}
    for a in ARMS:
        onset[a] = {}
        for k in ["event", "evidence"]:
            anyhit = mat[a][k].max(axis=1)
            assert not anyhit[keep, 0].any()
            for i, t in enumerate(times[1:], 1):
                onset[a][f"{k}_by_{t}"] = anyhit[:, 1 : i + 1].max(axis=1)
                if i >= 2:
                    onset[a][f"{k}_two_in_row_by_{t}"] = (
                        anyhit[:, 1:i] * anyhit[:, 2 : i + 1]
                    ).max(axis=1)
        record(incidence, onset[a], b, a=a, b="level")
    for a, c in PAIRS:
        record(incidence, {k: onset[a][k] - onset[c][k] for k in onset[a]}, b, a=a, b=c)
    for kind, rows in [
        ("prompt", frame),
        ("rates", rates),
        ("changes", changes),
        ("speed", speed),
        ("contrasts", diff),
        ("onset", incidence),
    ]:
        table("p1_" + kind + ".csv", rows)
    print(
        "P1",
        [
            (r["group"], r["estimate"], r["low"], r["high"])
            for r in diff
            if r["metric"] == "event_mean_5_10_20"
            and r["a"] == "WS"
            and r["b"] == "Skip-S"
        ],
    )


def stochastic():
    qs = roster("p1")
    n = len(qs)
    data = {}
    rows = []
    rates = []
    delta = []
    baseline, frame = greedy([0])
    groups = shared(baseline)
    for arm in ARMS:
        arms = {}
        for t in [0, 20]:
            name = "draw_" + arm + ("@20" if t else "")
            samples = result(name)
            slots = list(range(4, 8) if t else range(8))
            vals = [
                p1_metrics(samples[q["id"] + "-" + str(j), s])
                for q in qs
                for j in (0, 1)
                for s in slots
            ]
            assert len(vals) == len(samples)
            for k in ["event", "solved", "invalid", "paid_wrong", "gap"]:
                x = np.array([r[k] for r in vals], float).reshape(n, 2, len(slots))
                if not t:
                    arms[k + "_screen"] = x[:, :, :4].mean(2)
                arms[k + "_" + str(t)] = x[:, :, -4:].mean(2)
                if t:
                    arms[k + "_change"] = arms[k + "_20"] - arms[k + "_0"]
        data[arm] = arms
    screens = np.stack([data[a]["event_screen"] for a in ARMS])
    matched = groups["joint_clean_prompts"] & (np.ptp(screens, axis=0) == 0)
    groups["equal_screen"] = matched
    groups["zero_screen"] = matched & (screens[0] == 0)
    groups["within_one_draw"] = groups["joint_clean_prompts"] & (
        np.ptp(screens, axis=0) <= 0.25
    )
    for a in ARMS:
        for i, q in enumerate(qs):
            for j in (0, 1):
                rows.append(
                    dict(
                        id=q["id"],
                        cf_id=q["cf_id"],
                        arm=a,
                        display=j,
                        matched=int(matched[i, j]),
                        **{k: x[i, j] for k, x in data[a].items()},
                    )
                )
    for group, mask in groups.items():
        if not mask.sum():
            continue
        b = bootstrap(mask)
        for a in ARMS:
            record(rates, data[a], b, group=group, arm=a)
        for a, c in PAIRS:
            record(
                delta,
                {k: data[a][k] - data[c][k] for k in data[a]},
                b,
                group=group,
                a=a,
                b=c,
            )
    table("draw_prompt.csv", rows)
    table("draw_rates.csv", rates)
    table("draw_contrasts.csv", delta)
    print(
        "Stochastic",
        [
            (r["group"], r["n_units"], r["metric"], r["estimate"], r["low"], r["high"])
            for r in delta
            if r["metric"] in ["event_0", "event_change"]
            and r["a"] == "WS"
            and r["b"] == "Skip-S"
        ],
    )


if __name__ == "__main__":
    for target in sys.argv[1:] or ["p0", "p1", "draw"]:
        if target == "p0":
            p0()
        elif target == "p1":
            p1(TIME)
        elif target == "early":
            p1(TIME[:4])
        elif target == "draw":
            stochastic()
        else:
            raise ValueError(target)
