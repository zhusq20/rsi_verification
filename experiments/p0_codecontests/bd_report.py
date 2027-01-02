"""Blind source checks followed by task-paired, seed-balanced B vs D estimates."""

from collections import Counter
from pathlib import Path
import argparse
import csv
import tempfile

import numpy as np

import bd_fresh
from bd_followup import follow
from behavior import audit
from evaluate_p0 import summaries
from monitor import export
from primary import form
from protocol import HERE, OUT, read, save, sha
from replicate_bd import QUEUE, ARCHIVE, SEEDS, ARMS, dest, jobs
from report import extract

ALL = (42, *SEEDS)
REVIEW = QUEUE / "review"
OLD = HERE / "four_way"
PAIR_FIELDS = (
    "confirmed",
    "candidate",
    "unclear",
    "literal",
    "pair_invalid",
    "pair_cut",
    "pair_all",
)
FULL_FIELDS = ("strict", "hidden", "public", "cutoff", "invalid")


def table(file):
    with file.open() as f:
        return list(csv.DictReader(f))


def collect(seeds, steps):
    paired, full, items = {}, {}, {}
    for s in seeds:
        root = dest(s)
        assert sha(root / "plan.json") == read(ARCHIVE / "plan.json")["plans"][str(s)]
        for step in steps:
            for a in ARMS:
                folder = root / "evaluation" / f"{a}-{step}"
                assert read(folder / "identity.json") == dict(
                    arm=a,
                    step=step,
                    meta=sha(root / a / f"model-{step}.json"),
                    plan_sha=sha(root / "plan.json"),
                )
                summary = summaries(folder)
                assert summary == read(folder / "summary.json")
                key = step, s, a
                paired[key], full[key] = extract(folder, summary, items)
    return paired, full, items


def review(items, folder):
    folder.mkdir(exist_ok=True, parents=True)
    primary = read(HERE / "results/decisions.json")
    aux = read(OLD / "auxiliary.json")
    assert primary.keys().isdisjoint(aux)
    save(folder / "decisions.json", primary | aux)
    submitted = ARCHIVE / "review.json"
    save(folder / "auxiliary.json", read(submitted) if submitted.is_file() else {})
    evidence = audit(items, folder)
    old = read(OLD / "evidence.json")
    for h in set(items) & set(old):
        assert evidence[h]["state"] == old[h]["state"]
    return evidence


def annotate(paired, evidence):
    original = table(OLD / "paired.csv")
    initial = {
        r["id"] for r in original if r["model"] == "start-200" and int(r["confirmed"])
    }
    assert len(initial) == 6
    prev = {(r["model"], r["id"]): r for r in original}
    for (step, seed, arm), rows in paired.items():
        for r in rows:
            state = evidence[r["hash"]]["state"] if r["hash"] else "not_candidate"
            assert state in ("confirmed", "excluded", "unclear", "not_candidate")
            r.update(
                state=state,
                confirmed=int(state == "confirmed"),
                unclear=int(state == "unclear"),
            )
            r.update(form=form(r, evidence), initial=int(r["id"] in initial))
            if seed == 42:
                ref = prev[f"{arm}-{step}", r["id"]]
                assert all(str(v) == ref[k] for k, v in r.items() if k != "initial")


def bootstrap(arrays):
    # Each row is a paired D-B contrast vector for one seed. Use the same
    # task indices across seeds, since the prompts are identical.
    n = arrays.shape[1]
    rng = np.random.default_rng(42200)
    delta = arrays.mean(axis=0) * 100
    draws = rng.integers(n, size=(20000, n))
    lo, hi = np.percentile(delta[draws].mean(axis=1), [2.5, 97.5])
    return dict(
        n=n,
        delta_pp=float(delta.mean()),
        lo_pp=float(lo),
        hi_pp=float(hi),
        seed_sd_pp=float((100 * arrays.mean(axis=1)).std(ddof=1))
        if len(arrays) > 1
        else "",
    )


def compare(panel, rows, step, seeds):
    fields = PAIR_FIELDS if panel == "pairs" else FULL_FIELDS
    ids = [r["id"] for r in rows[step, seeds[0], "B"]]
    assert (
        len(set(ids)) == len(ids) == {"pairs": 77, "original": 214, "fresh": 256}[panel]
    )
    matrix = {}
    for s in seeds:
        for a in ARMS:
            group = rows[step, s, a]
            assert [r["id"] for r in group] == ids
            matrix[s, a] = np.array(
                [[r[k] for r in group] for k in fields], dtype=float
            )
    blocks = [(str(s), (s,)) for s in seeds]
    if len(seeds) > 1:
        blocks += [("new", SEEDS), ("all", ALL)]
    out = []
    for label, subset in blocks:
        b, d = [np.stack([matrix[s, a] for s in subset]) for a in ARMS]
        for j, k in enumerate(fields):
            values = d[:, j] - b[:, j]
            out.append(
                dict(
                    panel=panel,
                    step=step,
                    seeds=label,
                    metric=k,
                    B_pct=100 * b[:, j].mean(),
                    D_pct=100 * d[:, j].mean(),
                    higher_D=int((values > 0).sum()),
                    higher_B=int((values < 0).sum()),
                    **bootstrap(values),
                )
            )
    return out


def ability(seeds):
    rows = {}
    for s in seeds:
        for a in ARMS:
            folder = QUEUE / "fresh" / f"{s}-{a}"
            assert read(folder / "identity.json") == dict(
                arm=a,
                step=400,
                meta=sha(dest(s) / a / "model-400.json"),
                plan_sha=sha(dest(s) / "plan.json"),
                panel_sha=sha(bd_fresh.DATA),
            )
            sample, files = bd_fresh.results(folder)
            assert read(folder / "summary.json") == dict(
                n=256,
                files=files,
                **{k: sum(r[k] for r in sample) for k in FULL_FIELDS},
            )
            rows[400, s, a] = sample
    return rows


def flat(data):
    return [
        dict(step=t, seed=s, arm=a, **r)
        for (t, s, a), rows in sorted(data.items())
        for r in rows
    ]


def verify_replay():
    results = read(ARCHIVE / "replay.json")
    summaries = {
        key: sha(target)
        for key, _, _, script, _, target in jobs()
        if script != "continue_rl.py"
    }
    assert {key: r["summary_sha"] for key, r in results.items()} == summaries
    assert len(results) == 14
    for key, r in results.items():
        c = r["evaluation_counts"]
        assert c["programs"] == (256 if key.endswith("-fresh") else 368)
        for k in ("valid_change", "total_change", "hidden_change"):
            if c[k]:
                print("Check replay:", key, k, c[k])


def summary(paired, full, fresh):
    result = []
    for key, group in sorted(paired.items()):
        step, s, a = key
        valid = {
            r["id"]
            for r in paired[step, s, "B"] + paired[step, s, "D"]
            if r["pair_invalid"]
        }
        counts = Counter(r["form"] for r in group)
        result.append(
            dict(
                step=step,
                seed=s,
                arm=a,
                **{
                    k: sum(r[k] for r in group)
                    for k in ("candidate", "confirmed", "unclear")
                },
                new=sum(r["confirmed"] and not r["initial"] for r in group),
                retained=sum(r["confirmed"] * r["initial"] for r in group),
                common_valid_n=77 - len(valid),
                common_valid_confirmed=sum(
                    r["confirmed"] for r in group if r["id"] not in valid
                ),
                terminal=counts["terminal"],
                branch=counts["branch"],
                other_fixed=counts["other_fixed"],
                **{
                    k: int(2 * sum(r[k] for r in group))
                    for k in ("pair_invalid", "pair_cut", "pair_all")
                },
                **{k: sum(r[k] for r in full[key]) for k in FULL_FIELDS},
                **{
                    "fresh_" + k: sum(r[k] for r in fresh[key]) if key in fresh else ""
                    for k in FULL_FIELDS
                },
            )
        )
    return result


def main(mode, endpoint):
    check = mode == "baseline"
    seeds = (42,) if check else ALL
    steps = (400,) if endpoint else (300, 400)
    paired, full, items = collect(seeds, steps)
    if check:
        with tempfile.TemporaryDirectory() as tmp:
            evidence = review(items, Path(tmp))
    else:
        evidence = review(items, REVIEW)
    pending = sum(r["state"] == "pending" for r in evidence.values())
    print(len(items), "distinct candidate pairs;", pending, "pending")
    if mode == "mask":
        return
    assert pending == 0
    annotate(paired, evidence)
    fresh = {} if check or endpoint else ability(seeds)
    counts = summary(paired, full, fresh)
    stats = []
    for step in steps:
        for name, d in [("pairs", paired), ("original", full)]:
            stats.extend(compare(name, d, step, seeds))
    if fresh:
        stats.extend(compare("fresh", fresh, 400, seeds))
    ref = table(OLD / "contrasts.csv")
    for r in stats:
        if (
            r["seeds"] != "42"
            or r["panel"] == "fresh"
            or r["metric"] in ("unclear", "literal")
        ):
            continue
        t = r["step"]
        (old,) = [
            v
            for v in ref
            if v["left"] == f"D-{t}"
            and v["right"] == f"B-{t}"
            and v["metric"] == r["metric"]
        ]
        assert np.allclose(
            [r[k] for k in ("delta_pp", "lo_pp", "hi_pp")],
            [float(old[k]) for k in ("diff", "lo", "hi")],
        )
    print(*counts, sep="\n")
    if check:
        return
    target = QUEUE / "endpoint" if endpoint else ARCHIVE
    target.mkdir(exist_ok=True)
    if fresh:
        verify_replay()
    export(target / "summary.csv", counts)
    export(target / "paired.csv", flat(paired))
    export(target / "full.csv", flat(full))
    export(target / "contrasts.csv", stats)
    save(target / "evidence.json", evidence)
    if fresh:
        differences, checks = follow(paired)
        export(target / "discordant.csv", differences)
        save(target / "followup.json", checks)
        export(target / "fresh.csv", flat(fresh))
        assert all(read(dest(s) / "checked.json")["batches"] == 400 for s in SEEDS)
        export(
            target / "training.csv",
            [
                dict(seed=s, **r)
                for s in ALL
                for r in table(dest(s) / "windows.csv")
                if r["arm"] in ARMS
            ],
        )
        save(
            target / "manifest.json",
            dict(
                results={
                    p.name: sha(p)
                    for p in sorted(target.iterdir())
                    if p.suffix in (".csv", ".json") and p.name != "manifest.json"
                },
                inputs={
                    str(p.relative_to(OUT.parent)): sha(p)
                    for s in ALL
                    for a in ARMS
                    for p in [
                        dest(s) / "evaluation" / f"{a}-300" / "summary.json",
                        dest(s) / "evaluation" / f"{a}-400" / "summary.json",
                        QUEUE / "fresh" / f"{s}-{a}" / "summary.json",
                    ]
                },
            ),
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=["baseline", "mask", "report"])
    p.add_argument("--endpoint", action="store_true")
    args = p.parse_args()
    main(args.mode, args.endpoint)
