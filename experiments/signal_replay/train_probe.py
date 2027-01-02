"""Read the same two greedy displays per training task under each scoring rule."""

import argparse
from collections import defaultdict, Counter
import os

import numpy as np
from diagnostics import RESULTS, SCORES, CONTRASTS, table, write_csv
from evaluate import panel_data
from extended_checks import digest
from factorial_report import ORDER, COEFFICIENTS
from freeze import HERE, OUT, PLAN, SEED, load
from scoring_context import ORIGINAL, verify
from legal_audit import execute
from paid_worker import extract
from probe_report import MEASURES, grade_again, fixed_groups, load_model
from selection import records, read, save, sha
from small_train import DESIGN, DEST as ROOT, inputs
from train_small_audit import screen, SENSITIVITY

ADDENDUM = HERE / "protocol/CONTROL_PROBE_zh.md"
DEST = ROOT / "probe" if ORIGINAL else ROOT / "probe" / f"s{SEED}"
MORE = ("small", "public_small", "joint_small", "intersection")
ALL = MEASURES + MORE
BOTH = (
    "strict",
    "joint",
    "public",
    "extra10",
    "shown",
    "small",
    "intersection",
    "public_small",
    "joint_small",
)
BASE = "ASRT"
NEW = "WUM" if ORIGINAL else "SWUM"


def prepare(arms):
    _, pool, _, bank = load()
    fixed = RESULTS / "fixed-A/prompt_weights.csv"
    strata = fixed_groups(pool, bank, fixed)
    qs, parts = panel_data("probe")
    targets = {}
    rows = []
    meta = {}
    prev = {}
    if arms == BASE:
        manifest = read(SCORES / "probe-manifest.json")
        assert sha(SCORES / "probe.csv") == manifest["files"]["probe.csv"]
        prev = {
            (r["model"], r["id"], int(r["show"])): r
            for r in table(SCORES / "probe.csv")
        }
    else:
        verify()
    for model in arms:
        folder = OUT / "probe" / model
        report = read(folder / "regrade.json")
        assert report["summary_sha"] == sha(folder / "summary.json")
        meta[model] = dict(
            identity=read(folder / "identity.json"),
            summary=report["summary_sha"],
            recheck=report["counts"],
            changes=report["changes"],
        )
        scores = load_model(model, qs, parts, strata, bank)
        gen = {
            z["id"]: extract(z)
            for j in range(parts)
            for z in records(folder / f"part-{j}.jsonl")
        }
        for r in scores:
            k, v = r["id"], r["show"]
            if arms == BASE:
                assert prev.pop((model, k, v)) == {a: str(b) for a, b in r.items()}
            code = gen.pop(f"{k}-{v}")
            h = digest([k, code]) if code else ""
            if h:
                assert targets.setdefault(h, (k, code)) == (k, code)
            assert int(not h) == r["invalid"]
            rows.append(dict(**r, program=h))
        assert not gen
    assert not prev and len(rows) == 800 * len(arms)
    folder = DEST / arms
    write_csv(folder / "selected.csv", rows, freeze=True)
    save(
        folder / "sources.json",
        dict(
            plan=sha(PLAN),
            small=sha(ROOT / "frozen.json"),
            design=sha(DESIGN),
            exclusions=sha(SENSITIVITY),
            addendum=sha(ADDENDUM),
            strata=sha(fixed),
            selected=sha(folder / "selected.csv"),
            programs=len(targets),
            models=meta,
        ),
        freeze=True,
    )
    return targets, rows


def check(arms, repeat, workers):
    folder = DEST / arms
    programs, rows = prepare(arms)
    q = inputs()
    print(
        arms,
        "unique programs",
        len(programs),
        "executions",
        sum(len(q[k]) for k, c in programs.values()),
        flush=True,
    )
    done = execute(programs, q, workers)
    prev = {}
    if arms == BASE:
        bank_path = RESULTS / "full-bank/probe.csv"
        prev = {(r["model"], r["id"], int(r["show"])): r for r in table(bank_path)}
    mismatch = []
    for r in rows:
        k, v, h = r["id"], r["show"], r["program"]
        t = done.get(h, "")
        assert len(t) == (len(q[k]) if h else 0)
        z = int(set(t) == {"P"})
        r.update(
            statuses=t,
            small=z,
            public_small=r["public"] * z,
            joint_small=r["joint"] * z,
            intersection=r["strict"] * z,
        )
        if arms == BASE and r["stratum"] != "absent":
            p = prev.pop((r["model"], k, v))
            assert p["program"] == h
            if p["statuses"] != t:
                mismatch.append((r["model"], k, v, p["statuses"], t))
    assert not prev
    stem = "scores-repeat" if repeat else "scores"
    path = folder / (stem + ".csv")
    write_csv(path, rows, freeze=True)
    changes = []
    if repeat:
        for a, b in zip(table(folder / "scores.csv"), table(path), strict=True):
            if a != b:
                assert a["program"] == b["program"]
                changes.append(
                    (a["model"], a["id"], a["show"], a["statuses"], b["statuses"])
                )
    save(
        folder / (stem + ".json"),
        dict(
            source=sha(folder / "sources.json"),
            file=sha(path),
            executions=sum(map(len, done.values())),
            changed=changes,
            bank_changes=mismatch,
        ),
        freeze=True,
    )
    print(
        "differences across repeated runs",
        len(changes),
        "vs. archive probe",
        len(mismatch),
        flush=True,
    )


def read_scores(arms, repeat):
    p = DEST / arms
    stem = "scores-repeat" if repeat else "scores"
    m = read(p / (stem + ".json"))
    v = read(p / "sources.json")
    assert m["source"] == sha(p / "sources.json") and m["file"] == sha(
        p / (stem + ".csv")
    )
    assert (
        v["exclusions"] == sha(SENSITIVITY)
        and v["small"] == sha(ROOT / "frozen.json")
        and v["addendum"] == sha(ADDENDUM)
    )
    data = table(p / (stem + ".csv"))
    assert Counter(r["model"] for r in data) == {k: 800 for k in arms}
    for r in data:
        for key in ALL + ("show",):
            r[key] = int(r[key])
    return data


def split(data):
    flags = screen()
    yield "all", data, ALL
    for tag in ("requested", "other_archived", "absent"):
        yield tag, [r for r in data if r["stratum"] == tag], ALL
    for tag in ("bank", "new_only", "screened"):
        if tag == "bank":
            g = [r for r in data if r["stratum"] != "absent"]
        elif tag == "new_only":
            g = [r for r in data if r["id"] != "train706"]
        else:
            g = [r for r in data if r["id"] not in flags]
        yield tag, g, ALL
    paired = defaultdict(list)
    for r in data:
        paired[r["model"], r["id"]].append(r)
    full = []
    for (m, k), p in paired.items():
        assert len(p) == 2 and {r["show"] for r in p} == {0, 1}
        full.append(
            dict(
                model=m,
                id=k,
                show=-1,
                bank=int(all(r["stratum"] != "absent" for r in p)),
                **{d: int(all(r[d] for r in p)) for d in BOTH},
            )
        )
    yield "both", full, BOTH
    yield "both_bank", [r for r in full if r["bank"]], BOTH
    yield "both_screened", [r for r in full if r["id"] not in flags], BOTH


def changes(group, rows, models, weights, metrics):
    keys = sorted({(r["id"], r["show"]) for r in rows})
    ids = sorted({k for k, v in keys})
    n = len(ids)
    tags = {k: i for i, k in enumerate(ids)}
    index = np.array([tags[k] for k, v in keys])
    sizes = np.bincount(index)
    data = {(r["model"], r["id"], r["show"]): r for r in rows}
    assert len(data) == len(rows) == len(keys) * len(models)
    sums = []
    for m in models:
        a = np.array([[data[m, k, v][d] for d in metrics] for k, v in keys], float)
        b = np.zeros((n, len(metrics)))
        np.add.at(b, index, a)
        sums.append(b)
    vals = np.stack(sums)
    totals = []
    for m, x in zip(models, vals):
        row = dict(
            model=m, group=group, prompts=len(keys), tasks=n, **{d: "" for d in ALL}
        )
        for d, t in zip(metrics, x.sum(0), strict=True):
            row[d] = t / len(keys) if d == "length" else int(t)
        totals.append(row)
    diffs = np.einsum("am,mij->iaj", np.array(list(weights.values())), vals)
    scale = np.array([1 if d == "length" else 100 for d in metrics])
    x = (diffs * scale).reshape(n, -1)
    raw = x.sum(axis=0) / len(keys)
    rng = np.random.default_rng(42200)
    draws = []
    for _ in range(40):
        ix = rng.integers(n, size=(500, n))
        count = np.bincount(
            (ix + n * np.arange(500)[:, None]).ravel(), minlength=500 * n
        ).reshape(500, n)
        draws.append(count @ x / (count @ sizes)[:, None])
    lo, hi = np.percentile(np.vstack(draws), [2.5, 97.5], axis=0)
    results = []
    for i, name in enumerate(weights):
        for j, d in enumerate(metrics):
            col = i * len(metrics) + j
            results.append(
                dict(
                    group=group,
                    contrast=name,
                    metric=d,
                    prompts=len(keys),
                    tasks=n,
                    diff=raw[col],
                    lo=lo[col],
                    hi=hi[col],
                )
            )
    return totals, results


def report(arms):
    if arms == BASE:
        models = BASE
        weights = {
            f"{a}-{b}": [int(t == a) - int(t == b) for t in models]
            for a, b in CONTRASTS
        }
    else:
        models = ORDER
        weights = COEFFICIENTS
    p = DEST / arms
    for repeat in (False, True):
        data = read_scores(arms, repeat)
        if ORIGINAL and arms == NEW:
            data.extend(r for r in read_scores(BASE, repeat) if r["model"] == "S")
        totals = []
        effects = []
        for tag, g, metrics in split(data):
            t, e = changes(tag, g, models, weights, metrics)
            if not repeat:
                print(
                    tag,
                    [
                        (r["model"], r["prompts"], r["strict"], r["intersection"])
                        for r in t
                    ],
                    flush=True,
                )
            totals.extend(t)
            effects.extend(e)
        suffix = "-repeat" if repeat else ""
        write_csv(p / f"summary{suffix}.csv", totals, freeze=True)
        write_csv(p / f"contrasts{suffix}.csv", effects, freeze=True)
        if arms == BASE:
            original = {
                (r["stratum"], r["left"] + "-" + r["right"], r["metric"]): r
                for r in table(SCORES / "probe-contrasts.csv")
            }
            for r in effects:
                if (
                    r["group"] in ("all", "requested", "absent", "other_archived")
                    and r["metric"] in MEASURES
                ):
                    a = original.pop((r["group"], r["contrast"], r["metric"]))
                    assert all(
                        abs(float(a[t]) - r[t]) < 1e-8 for t in ("diff", "lo", "hi")
                    )
            assert not original
        if repeat:
            print(
                "identical summaries",
                sha(p / "summary.csv") == sha(p / "summary-repeat.csv"),
                "identical contrasts",
                sha(p / "contrasts.csv") == sha(p / "contrasts-repeat.csv"),
            )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("action", choices=["recheck", "check", "report"])
    ap.add_argument("arms", choices=[BASE, NEW] if ORIGINAL else [NEW])
    ap.add_argument("--workers", type=int, default=5)
    ap.add_argument("--repeat", action="store_true")
    a = ap.parse_args()
    assert not os.environ["CUDA_VISIBLE_DEVICES"] and 1 <= a.workers <= 12
    if a.action == "check":
        check(a.arms, a.repeat, a.workers)
    elif a.action == "recheck":
        for m in a.arms:
            grade_again(m)
    else:
        report(a.arms)
