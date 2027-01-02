"""Join fixed-program scores to held-out outcomes after all slot decisions are frozen."""

import argparse
from collections import Counter, defaultdict
from statistics import mean, median

from diagnostics import RESULTS, SCORES, table, write_csv
from selection import key, read, sha, save, jsonl
from slot_step import (
    CONFIG,
    CELLS,
    declared,
    DEST,
    FIRST,
    LAST,
    FOLDER,
    OUT,
    alternative,
)

BANK = RESULTS / "full-bank/first.csv"
PRE = RESULTS / "train-small/probe/ASRT/scores.csv"
ALLOCATION = SCORES / "slot-membership.csv"
TAGS = ("history", "alternative", "gap", "toward_pass", "toward_strict")
GROUPS = (
    "all",
    "history_wins",
    "baseline_wins",
    "both_pass",
    "neither",
    "syntax",
    "common",
    "R_only",
    "T_only",
)


def prompt(r):
    return r["id"], int(r["show"])


def evidence():
    cards = read(CONFIG)
    for name, value in declared().items():
        assert cards[name] == value
    assert read(PRE.with_suffix(".json"))["file"] == sha(PRE)
    assert read(PRE.with_name("scores-repeat.json"))["file"] == sha(
        PRE.with_name("scores-repeat.csv")
    )
    old = {prompt(r): r for r in table(BANK)}
    start = {prompt(r): r for r in table(PRE) if r["model"] == "A"}
    comp = {
        prompt(r): r
        for r in table(PRE.with_name("scores-repeat.csv"))
        if r["model"] == "A"
    }
    possible = {key(r): r for r in cards["eligibility"]}
    assert set(old) == set(possible) and len(start) == len(comp) == 800
    raw = alternative()
    index = {}
    for row in table(ALLOCATION):
        t = int(row["step"])
        q = prompt(row)
        spec = possible[q]
        assert old[q]["program"] == row["program"]
        assert int(start[q]["length"]) == spec["n_a"] == len(raw[q]["tokens"])
        assert int(row["tokens"]) == spec["n_h"]
        assert int(start[q]["same_code"]) == int(spec["alternative"] == "same")
        assert all(comp[q][m] == start[q][m] for m in ("strict", "intersection"))
        h, b = int(old[q]["intersection"]), int(start[q]["intersection"])
        s, u = int(old[q]["strict"]), int(start[q]["strict"])
        assert h <= s and b <= u and s == int(row["strict"])
        label = {
            (1, 1): "both_pass",
            (1, 0): "history_wins",
            (0, 1): "baseline_wins",
            (0, 0): "neither",
        }[h, b]
        index[t, q] = dict(
            step=t,
            **spec,
            partition=row["partition"],
            target=int(row["target"]),
            quality=label if spec["alternative"] == "ok" else "missing",
            history_verified=h,
            baseline_verified=b,
            history_strict=s,
            baseline_strict=u,
        )
    assert len(index) == 275
    return index


def side(v, display):
    if display == "own":
        return v[0]
    if display == "other":
        return v[1]
    assert display == "specific"
    return v[0] - v[1]


def endpoints(values, display, i, ref):
    out = {}
    for name, rs in values.items():
        r = rs[i]
        h = side(r["history"], display)
        has = ref["alternative"] == "ok"
        assert has == (r["alternative"] is not None)
        fields = dict(history=h)
        if has:
            a = side(r["alternative"], display)
            fields.update(
                alternative=a,
                gap=h - a,
                toward_pass=(h - a)
                * (ref["history_verified"] - ref["baseline_verified"]),
                toward_strict=(h - a)
                * (ref["history_strict"] - ref["baseline_strict"]),
            )
        out[name] = fields
    return out


def effects(z, i, arm):
    """Keep coefficient 1/32 per retained slot. Evaluate T - R on either actual path."""
    swapped = (z["both"] - z["swap"]) * (1 if arm == "T" else -1)
    out = dict(priority=swapped)
    if i in (0, 1):
        drop = z["both"] - z[f"only{1 - i}"]
        solo = z[f"only{i}"] - z["none"]
        out.update(
            direct=drop,
            solo=solo,
            average=(drop + solo) / 2,
            interaction=drop - solo,
            full_pre=z["both"] - z["pre"],
            full_none=z["both"] - z["none"],
        )
    return out


def inspect_step(result, index):
    m = result["arm"]
    t = result["step"]
    ids = result["cells"]
    order = result["specs"]
    assert ids["both"] == [0, 1] and ids["only0"] == [0] and ids["only1"] == [1]
    assert len(ids["swap"]) == 2 and ids["none"] == []
    assert set(ids["both"] + ids["swap"]) == set(range(len(order)))
    assert set(result["stats"]) == set(CELLS)
    assert set(result["values"]) == {"pre", *CELLS}
    raw = result["values"]
    if ids["swap"] == ids["both"]:
        assert (
            raw["swap"] == raw["both"]
            and result["stats"]["swap"] == result["stats"]["both"]
        )
    for g in CELLS:
        assert result["stats"][g]["replay_nll"] == [
            -raw["pre"][j]["history"][0] for j in ids[g]
        ]
    for i, spec in enumerate(order):
        ref = index[t, key(spec)]
        assert all(ref[k] == v for k, v in spec.items())
        assert (i in ids["both"]) == (ref["partition"] in ("common", m + "_only"))
        assert (i in ids["swap"]) == (ref["partition"] != m + "_only")
        for display in ("own", "other", "specific"):
            zs = endpoints(raw, display, i, ref)
            for metric in zs["pre"]:
                z = {k: x[metric] for k, x in zs.items()}
                yield dict(
                    arm=m,
                    position=i,
                    **ref,
                    display=display,
                    metric=metric,
                    **z,
                    **{k: v for k, v in effects(z, i, m).items()},
                )


def summaries(items):
    grid = defaultdict(lambda: defaultdict(list))
    for row in items:
        tags = ["all", row["partition"]]
        if row["quality"] != "missing":
            tags.append(row["quality"])
        if row["tree_different"]:
            tags.append("syntax")
        for label in tags:
            assert label in GROUPS
            for name in (
                "priority",
                "direct",
                "solo",
                "average",
                "interaction",
                "full_pre",
                "full_none",
            ):
                if name not in row:
                    continue
                if label not in ("all", "syntax") and name not in (
                    "priority",
                    "direct",
                ):
                    continue
                grid[row["arm"], label, name, row["display"], row["metric"]][
                    row["step"]
                ].append(row[name])
    totals = []
    detail = []
    for (m, label, name, display, metric), values in grid.items():
        header = dict(arm=m, group=label, estimand=name, display=display, metric=metric)
        mu = {t: mean(g) for t, g in values.items()}
        for t, g in values.items():
            detail.append(dict(**header, step=t, n=len(g), mean=mu[t], total=sum(g)))
        for a, b in [(301, 400), (301, 325), (326, 350), (351, 375), (376, 400)]:
            if (a, b) != (301, 400) and (
                label != "all" or name not in ("priority", "direct")
            ):
                continue
            steps = [t for t in values if a <= t <= b]
            if not steps:
                continue
            actual = [mu[t] for t in steps]
            obs = [v for t in steps for v in values[t]]
            totals.append(
                dict(
                    **header,
                    start=a,
                    end=b,
                    eligible_steps=len(steps),
                    items=len(obs),
                    mean=mean(actual),
                    median=median(actual),
                    positive=sum(y > 0 for y in actual),
                    negative=sum(y < 0 for y in actual),
                    zero=actual.count(0),
                    slot_mean=mean(obs),
                    total_per_scheduled_step=sum(obs) / (b - a + 1),
                    mean_zero_if_empty=sum(actual) / (b - a + 1),
                    slot_positive=sum(y > 0 for y in obs),
                    slot_negative=sum(y < 0 for y in obs),
                )
            )
    return totals, detail


def process(m, index):
    root = FOLDER / m
    metadata = read(root / "summary.json")
    sha_config = sha(CONFIG)
    assert (
        metadata["exact"]
        and metadata["manifest"] == sha_config
        and metadata["arm"] == m
    )
    assert metadata["raw"] == read(OUT / f"{m}/model-400.json")["raw"]
    points, stats, records = [], [], []
    for t in range(FIRST, LAST + 1):
        path = root / f"step-{t}.json"
        assert metadata["steps"][t - FIRST] == sha(path)
        state = read(path)
        assert set(state) == {
            "manifest",
            "arm",
            "batch",
            "step",
            "specs",
            "cells",
            "values",
            "stats",
        }
        records.append(state)
        ref = read(OUT / f"{m}/step-{t}.json")
        assert state["manifest"] == sha_config and state["batch"] == ref["batch_sha"]
        assert state["stats"]["both"] == ref["update"]
        assert state["step"] == t and state["arm"] == m
        points.extend(inspect_step(state, index))
        for name, v in state["stats"].items():
            stats.append(
                dict(
                    arm=m,
                    step=t,
                    cell=name,
                    active=v["active"],
                    norm=v["norm"],
                    updated=int(v["updated"]),
                    clipped=int(v["norm"] > 1),
                )
            )
    a = read(CONFIG)["stats"][m]
    assert (
        len([r for r in points if r["metric"] == "gap" and "direct" in r])
        == 3 * a["ok"]
    )
    assert len([r for r in points if r["metric"] == "history"]) == 3 * 275
    log = DEST / m / "logprobs.jsonl"
    jsonl(log, records)
    scores, detail = summaries(points)
    for tag, rset in [
        ("measurements", points),
        ("steps", detail),
        ("summary", scores),
        ("cost", stats),
    ]:
        write_csv(DEST / m / (tag + ".csv"), rset, freeze=True)
    save(
        DEST / m / "verified.json",
        dict(
            **metadata,
            outputs={f.name: sha(f) for f in (log, *sorted((DEST / m).glob("*.csv")))},
        ),
        freeze=True,
    )
    for r in scores:
        if (
            r["start"] != 301
            or r["end"] != 400
            or r["display"] != "own"
            or r["metric"] not in ("gap", "toward_pass")
        ):
            continue
        if (
            r["group"] in ("all", "history_wins", "baseline_wins")
            and r["estimand"] == "direct"
        ) or (r["group"] in ("R_only", "T_only") and r["estimand"] == "priority"):
            print(
                m,
                r["group"],
                r["estimand"],
                r["metric"],
                r["eligible_steps"],
                r["items"],
                round(r["mean"], 7),
                r["positive"],
                r["negative"],
            )


def main(arms):
    index = evidence()
    write_csv(DEST / "items.csv", list(index.values()), freeze=True)
    for name in ("common", "R_only", "T_only"):
        print(
            name,
            Counter(r["quality"] for r in index.values() if r["partition"] == name),
        )
    for m in arms:
        process(m, index)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--arms", default="RT")
    args = ap.parse_args()
    assert set(args.arms) <= set("RT")
    main(args.arms)
