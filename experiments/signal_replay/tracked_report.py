"""Ask which copied training questions actually receive and retain usable answers."""

import argparse
from collections import Counter

import numpy as np

from diagnostics import RESULTS, SCORES, table, write_csv
from freeze import SEED
from incremental import key, trajectory
from selection import read, save, sha
from tracked_mask import DEST, DESIGN, REVIEW
from train_small_audit import screen
from within_tasks import SOURCES

PILOT = (("T", "R"), ("R", "S"), ("T", "S"))
FIELDS = (
    "candidate",
    "confirmed",
    "direct",
    "literal_both",
    "literal_one",
    "unclear",
    "any_joint",
    "both_joint",
    "any_strict",
    "both_strict",
    "any_intersection",
    "both_intersection",
    "any_invalid",
    "both_invalid",
    "any_cutoff",
    "any_same_code",
)
ADDITIONAL = (
    "one_pass",
    "invalid_no_pass",
    "valid_no_pass",
    "valid_both_fail",
    "valid_both_joint_no_solve",
    "unconfirmed_valid_no_pass",
)
CONTRAST = (
    "confirmed",
    "any_intersection",
    "both_intersection",
    "direct",
    "both_joint",
    "both_strict",
    "any_strict",
    "any_invalid",
)


def read_inputs(stage):
    files = []
    pairs = {}
    cohorts = [(42, "ASRT")]
    if stage != "pilot":
        cohorts.append((42, "WUM"))
    if stage == "replicas":
        cohorts.extend([(142, "SWUM"), (242, "SWUM")])
    ds = read(REVIEW)
    for seed, arms in cohorts:
        folder = DEST / f"s{seed}-{arms}"
        m = read(folder / "manifest.json")
        path = (
            (RESULTS / "train-small/probe/ASRT/scores.csv")
            if arms == "ASRT"
            else SOURCES[seed]
        )
        assert m["seed"] == seed and m["arms"] == arms and m["design"] == sha(DESIGN)
        assert m["scores"] == sha(path) and all(
            sha(folder / n) == v for n, v in m["files"].items()
        )
        files += [folder / "manifest.json", path]
        evidence = read(folder / "evidence.json")
        assert {k: ds[k] for k in ds.keys() & evidence.keys()} == read(
            folder / "review.json"
        )
        for r in table(folder / "pairs.csv"):
            k = r["id"]
            a = r["model"]
            assert a in arms and int(r["seed"]) == seed
            state = evidence[r["hash"]]["state"] if r["hash"] else "none"
            assert state == r["state"]
            x = {v: int(r[v]) for v in FIELDS}
            assert x["confirmed"] == int(state == "confirmed")
            assert not (
                x["confirmed"]
                and (x["any_strict"] or x["any_joint"] or x["any_invalid"])
            )
            assert x["both_intersection"] <= x["any_intersection"] <= x["any_strict"]
            assert (
                x["both_intersection"] <= x["both_joint"]
                and x["direct"] <= x["confirmed"]
            )
            x.update(
                one_pass=x["any_intersection"] - x["both_intersection"],
                invalid_no_pass=(1 - x["any_intersection"]) * x["any_invalid"],
                valid_no_pass=(1 - x["any_intersection"]) * (1 - x["any_invalid"]),
                valid_both_fail=(1 - x["any_strict"]) * (1 - x["any_invalid"]),
                valid_both_joint_no_solve=(1 - x["any_intersection"]) * x["both_joint"],
                unconfirmed_valid_no_pass=(1 - x["any_intersection"])
                * (1 - x["any_invalid"])
                * (1 - x["confirmed"]),
            )
            assert (
                x["both_intersection"]
                + x["one_pass"]
                + x["invalid_no_pass"]
                + x["unconfirmed_valid_no_pass"]
                + x["confirmed"]
                == 1
            )
            unit = pairs.setdefault((seed, a), {})
            assert k not in unit
            unit[k] = x
    ids = tuple(pairs[42, "A"])
    assert len(ids) == 400 and all(tuple(d) == ids for d in pairs.values())
    return ids, pairs, files


def lookup(ids):
    first = RESULTS / "full-bank/audit.csv"
    bank = {key(r): r for r in table(first)}
    files = [first, SCORES / "replays.csv"]
    assert len(bank) == 420
    counts = {}
    for f in ("archive", "strict", "intersection", "best_intersection"):
        counts[f] = Counter(
            {q: 1 if f == "archive" else int(r[f]) for q, r in bank.items()}
        )
    for m in "ASRT":
        f = trajectory(m) / "events.csv"
        files.append(f)
        events = table(f)
        counts[m + "_events"] = Counter(key(r) for r in events)
        counts[m + "_literal"] = Counter(
            key(r) for r in events if int(r["direct"]) == 4
        )
        counts[m + "_covered"] = Counter(key(r) for r in events if int(r["covered"]))
        counts[m + "_quality"] = Counter(
            key(r) for r in events if counts["intersection"][key(r)]
        )
    allslots = table(SCORES / "replays.csv")
    for m in ("R", "T", "priority"):
        slots = [
            r
            for r in allslots
            if (
                r["model"] == "T" and r["hit"] == "True"
                if m == "priority"
                else r["model"] == m
            )
        ]
        assert len(slots) == (75 if m == "priority" else 200)
        counts[m + "_slots"] = Counter(key(r) for r in slots)
        counts[m + "_pass"] = Counter(
            key(r) for r in slots if counts["intersection"][key(r)]
        )
    values = {
        k: {f: sum(c[k, j] for j in (0, 1)) for f, c in counts.items()} for k in ids
    }
    for k, v in values.items():
        assert 0 <= v["intersection"] <= v["best_intersection"] <= v["archive"] <= 2
        assert v["priority_slots"] <= v["T_slots"] and v["priority_pass"] <= v["T_pass"]
    return files, values


def groups(ids, ref, old):
    risk = screen()
    prior = [k for k in ids if ref[k]["confirmed"]]
    assert not any(ref[k]["any_intersection"] for k in prior)
    yield "all", ids
    yield "initial", prior
    yield "other", [k for k in ids if not ref[k]["confirmed"]]
    yield "initial_direct", [k for k in prior if ref[k]["direct"]]
    yield "initial_screened", [k for k in prior if k not in risk]
    yield (
        "initial_or_unclear",
        [k for k in ids if ref[k]["confirmed"] or ref[k]["unclear"]],
    )
    yield "initial_first", [k for k in prior if old[k]["intersection"]]
    yield (
        "initial_other_history",
        [k for k in prior if old[k]["archive"] and not old[k]["intersection"]],
    )
    yield "initial_absent", [k for k in prior if not old[k]["archive"]]
    yield "initial_any_history_pass", [k for k in prior if old[k]["best_intersection"]]
    yield (
        "initial_no_history_pass",
        [k for k in prior if not old[k]["best_intersection"]],
    )


def compare(subset, group, pairs, contrasts, aggregate):
    n = len(subset)

    def values(seed, arm):
        obj = pairs[seed, arm]
        return np.array([[obj[k][f] for f in CONTRAST] for k in subset], dtype=float)

    draws = np.random.default_rng(42200).multinomial(n, [1 / n] * n, 20000)
    for left, r, seeds in contrasts:
        diff = np.mean([values(s, left) - values(s, r) for s in seeds], axis=0)
        ci = np.percentile((draws @ diff) * (100 / n), [2.5, 97.5], axis=0)
        for j, f in enumerate(CONTRAST):
            aggregate.append(
                dict(
                    group=group,
                    model=left + "-" + r,
                    seeds="/".join(map(str, seeds)),
                    metric=f,
                    tasks=n,
                    positive=int((diff[:, j] > 0).sum()),
                    negative=int((diff[:, j] < 0).sum()),
                    differences=diff[:, j].sum(),
                    pp=diff[:, j].mean() * 100,
                    lo=ci[0, j],
                    hi=ci[1, j],
                )
            )


def report(stage):
    assert SEED == 42
    ids, pairs, files = read_inputs(stage)
    others, old = lookup(ids)
    files += others
    ref = pairs[42, "A"]
    arms = [(left, r, [42]) for left, r in PILOT]
    if stage != "pilot":
        arms.append(("S", "W", [42]))
    if stage == "replicas":
        arms.extend(("S", "W", s) for s in ([142], [242], [142, 242], [42, 142, 242]))
    history = []
    summary = []
    contrasts = []
    for name, subset in groups(ids, ref, old):
        if not subset:
            continue
        n = len(subset)
        for f in old[ids[0]]:
            history.append(
                dict(
                    group=name,
                    metric=f,
                    tasks=n,
                    count=sum(old[k][f] for k in subset),
                    covered=sum(old[k][f] > 0 for k in subset),
                    ge_two=sum(old[k][f] >= 2 for k in subset),
                )
            )
        for (seed, a), values in pairs.items():
            metrics = {
                f: sum(values[k][f] for k in subset) for f in (*FIELDS, *ADDITIONAL)
            }
            summary.append(dict(group=name, seed=seed, model=a, tasks=n, **metrics))
        compare(subset, name, pairs, arms, contrasts)
    folder = DEST / stage
    names = ("paths.csv", "history.csv", "summary.csv", "effects.csv")
    risk = screen()
    paths = [
        dict(
            id=k,
            confirmed=ref[k]["confirmed"],
            direct=ref[k]["direct"],
            unclear=ref[k]["unclear"],
            risk=int(k in risk),
            **old[k],
        )
        for k in ids
    ]
    for f, rows in zip(names, (paths, history, summary, contrasts), strict=True):
        write_csv(folder / f, rows, freeze=True)
    save(
        folder / "report.json",
        dict(
            stage=stage,
            design=sha(DESIGN),
            files={str(f.relative_to(RESULTS)): sha(f) for f in files},
            tables={f: sha(folder / f) for f in names},
        ),
        freeze=True,
    )
    for r in summary:
        if r["group"] == "initial":
            print(
                r["seed"],
                r["model"],
                r["tasks"],
                "confirmed",
                r["confirmed"],
                "valid failures",
                r["unconfirmed_valid_no_pass"],
                "invalid failures",
                r["invalid_no_pass"],
                "one pass",
                r["one_pass"],
                "both pass",
                r["both_intersection"],
            )


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("stage", choices=["pilot", "controls", "replicas"])
    report(ap.parse_args().stage)
