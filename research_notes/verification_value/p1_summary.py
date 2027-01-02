"""Summarize saved development contrasts without fitting a selector."""

import csv
import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean, median
from p1_inventory import SOURCE, TESTS, signal, rows, split


def gap(row):
    return row[0] - row[1]


def gains(rec, k):
    runs = rec["runs"]
    return {
        q: gap(a) - gap(runs["base"]["scores"][q]) for q, a in runs[k]["scores"].items()
    }


def read(file):
    return json.loads(file.read_bytes())


def write(path, rows):
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def signs(values):
    return dict(
        positive=sum(v > 0 for v in values),
        negative=sum(v < 0 for v in values),
        zero=values.count(0),
    )


def verify_batch(rec, dev, excluded):
    # Reconstruct all 12 x 4 rewards from the original four test outcomes.
    raw = rows(SOURCE / f"A/batch-{rec['step']}.jsonl")
    ids = {r["id"] for r in raw}
    assert rec["evaluation"] == [q for q in dev if q not in ids]
    assert not set(rec["same"]) & excluded
    assert set(rec["same"]) <= ids
    options = {(o["qid"], o["test"]): o for o in rec["options"]}
    assert len(options) == len(rec["options"])
    active = {r["id"] for r in raw if r["adv"]}
    counts = {"base": 4 * len(active)}
    for q in ids - excluded:
        records = [r for r in raw if r["id"] == q]
        w = sum(1 << r["slot"] for r in records if r["scores"][1] == "P")
        if not w:
            continue
        for t in TESTS:
            o = options.pop((q, t + 1))
            result = sum(
                1 << r["slot"]
                for r in records
                if r["scores"][1] == r["scores"][t] == "P"
            )
            assert o["first"] == w and o["after"] == result
            name = "base" if signal(w) == signal(result) else f"{q}/{signal(result)}"
            assert name == o["label"]
            counts[name] = 4 * (len(active - {q}) + int(0 < result < 15))
    assert not options
    counts.update(repeat_base=counts["base"], repeat_changed=counts[rec["repeat_of"]])
    assert set(counts) == set(rec["runs"])
    for label, count in counts.items():
        r = rec["runs"][label]
        assert set(r["scores"]) == set(rec["evaluation"] + rec["same"])
        assert r["stats"]["active"] == count and r["stats"]["updated"] == bool(count)


def main(folder):
    plan = read(folder / "pilot.json")
    steps = plan["steps"]
    _, probes, _ = split()
    assert steps == [33, 34, 35, 36] and plan["dev"] == list(probes)[:24]
    assert set(plan["selected"]).isdisjoint(list(probes)[24:])
    groups = []
    actions = []
    branches = []
    for step in steps:
        path = folder / f"step-{step}.json"
        if not path.is_file():
            break
        rec = read(path)
        verify_batch(rec, plan["dev"], set(probes))
        runs = rec["runs"]
        dev = rec["evaluation"]
        assert rec["step"] == step and set(dev).issubset(plan["dev"])
        for name, r in runs.items():
            assert math.isclose(
                mean(gap(r["scores"][q]) for q in dev), r["J"], abs_tol=1e-14
            )
            if name.startswith("repeat"):
                continue
            source = name.partition("/")[0]
            d = gains(rec, name)
            y = mean(d[q] for q in dev)
            assert math.isclose(y, r["J"] - runs["base"]["J"], abs_tol=1e-14)
            halves = [
                mean(d[q] for q in h if q in dev)
                for h in (plan["dev"][:12], plan["dev"][12:])
            ]
            loo = [
                sum(d[q] for q in dev if q != excluded) / (len(dev) - 1)
                for excluded in dev
            ]
            repeat = (
                "repeat_base"
                if name == "base"
                else "repeat_changed"
                if name == rec["repeat_of"]
                else None
            )
            delta = abs(runs[repeat]["J"] - r["J"]) if repeat else None
            exact = (
                (
                    runs[repeat]["scores"] == r["scores"]
                    and runs[repeat]["stats"] == r["stats"]
                )
                if repeat
                else None
            )
            branches.append(
                dict(
                    step=step,
                    label=name,
                    n=len(dev),
                    J=r["J"],
                    Y=y,
                    first_half=halves[0],
                    second_half=halves[1],
                    loo_min=min(loo),
                    loo_max=max(loo),
                    same=d.get(source),
                    repeat_delta=delta,
                    repeat_equal=exact,
                    norm=r["stats"]["norm"],
                    updated=r["stats"]["updated"],
                    active=r["stats"]["active"],
                )
            )
        grouped = defaultdict(list)
        for o in rec["options"]:
            y = runs[o["label"]]["J"] - runs["base"]["J"]
            a = dict(
                step=step,
                **o,
                passes=o["first"].bit_count(),
                removed=o["first"].bit_count() - o["after"].bit_count(),
                Y=y,
            )
            grouped[o["qid"]].append(a)
            actions.append(a)
        for q, opts in grouped.items():
            assert [o["test"] for o in opts] == [1, 3, 4]
            ys = [o["Y"] for o in opts]
            removed = max(o["removed"] for o in opts)
            greedy = mean(o["Y"] for o in opts if o["removed"] == removed)
            groups.append(
                dict(
                    step=step,
                    qid=q,
                    passes=opts[0]["passes"],
                    distinct=len({o["label"] for o in opts}),
                    t1=ys[0],
                    t3=ys[1],
                    t4=ys[2],
                    spread=max(ys) - min(ys),
                    random=mean(ys),
                    greedy=greedy,
                    oracle=max(ys),
                    greedy_gain=greedy - mean(ys),
                    headroom=max(ys) - mean(ys),
                )
            )
    if not groups:
        return
    finished = (folder / "finished.json").exists()
    if finished:
        assert (len(branches), len(actions), len(groups)) == (28, 99, 33)
        assert sum(r["distinct"] > 1 for r in groups) == 16
        assert sum(r["label"] != "base" for r in actions) == 34
    for name, table in [
        ("branches", branches),
        ("actions", actions),
        ("groups", groups),
    ]:
        write(folder / f"{name}.csv", table)
    actual = [r for r in branches if r["label"] != "base"]
    print("counts", Counter(r["step"] for r in actual))
    print(
        "repeat",
        Counter(r["repeat_equal"] for r in branches if r["repeat_equal"] is not None),
    )
    print(
        "changed",
        signs([r["Y"] for r in actual]),
        "median abs",
        median(abs(r["Y"]) for r in actual),
    )
    print(
        "halves agree",
        sum(r["first_half"] * r["second_half"] > 0 for r in actual),
        "LOO stable",
        sum(r["loo_min"] * r["loo_max"] > 0 for r in actual),
    )
    source = [r for r in actual if r["same"] is not None]
    print(
        "source pairs",
        len(source),
        "same sign",
        sum(r["same"] * r["Y"] > 0 for r in source),
    )
    print("actions", signs([o["Y"] for o in actions]))
    for subset in [groups, *[[g for g in groups if g["step"] == s] for s in steps]]:
        if not subset:
            continue
        print(
            len(subset),
            "groups",
            {
                k: round(mean(r[k] for r in subset) * 1e6, 3)
                for k in ["random", "greedy", "oracle", "headroom", "greedy_gain"]
            },
        )
    print(
        "median informative spread",
        median(g["spread"] for g in groups if g["distinct"] > 1),
    )
    if finished:
        assert len({r["step"] for r in branches}) == 4
        print(read(folder / "finished.json"))


if __name__ == "__main__":
    main(Path(sys.argv[1]))
