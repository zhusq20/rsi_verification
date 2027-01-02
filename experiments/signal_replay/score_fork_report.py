"""Summarize same-state forks. Nearby steps are never treated as independent draws."""

from collections import Counter, defaultdict
from statistics import mean, median

from diagnostics import RESULTS, table, write_csv
from factorial_report import COEFFICIENTS
from freeze import OUT
from score_fork import (
    CELLS,
    DEST,
    FIRST,
    FOLDER,
    LAST,
    LOCAL,
    MANIFEST,
    TEMPS,
    declared,
)
from selection import key, read, save, sha, jsonl

PRE = "before"
ARM = (*CELLS, "R", "T")


def checks(root, name):
    path = root / "AS/checks.csv"
    assert sha(path) == read(path.with_suffix(".json"))["results"]
    size = {r["id"]: int(r[name]) for r in table(root / "inputs.csv")}
    return {
        r["program"]: (
            None if size[r["id"]] == 0 else int(r[name] == "P" * size[r["id"]])
        )
        for r in table(path)
    }, size


def join_tests():
    """Join scores by exact batch, question, prompt version and slot."""
    logs = RESULTS / "comparisons"
    data = read(logs / "AS/selection.json")
    assert data["roster"] == sha(logs / "AS/answers.csv")
    tests = {
        "ten": checks(logs, "extra"),
        "small": checks(RESULTS / "train-small/comparisons", "small"),
    }
    audit = defaultdict(lambda: defaultdict(list))
    for r in table(logs / "AS/answers.csv"):
        if r["model"] != "S":
            continue
        step, v = int(r["step"]), int(r["show"])
        k, h = r["id"], r["program"]
        g = audit[step, k, v]
        assert int(r["slot"]) == len(g["shown"])
        for t in ("shown", "joint"):
            g[t].append(int(r[t]))
        for t, (statuses, size) in tests.items():
            g[t].append(statuses[h] if h else (0 if size[k] else None))
        if g["small"][-1] is not None:
            g["intersection"].append(g["small"][-1] * g["ten"][-1])
    assert len(audit) == 3200 and all(len(g["shown"]) == 4 for g in audit.values())
    first = {
        (r["id"], int(r["show"])): r for r in table(RESULTS / "full-bank/first.csv")
    }
    failed = {
        (int(r["step"]), r["id"], int(r["show"])): r
        for r in table(RESULTS / "online-42-S/events.csv")
    }
    assert len(first) == 420 and len(failed) == 905
    return data["batches"]["S"], audit, first, failed


def difference(xs, y):
    """Mean of the positive class minus mean of the negative class."""
    assert len(xs) == len(y) == 4 and 0 < sum(y) < 4
    return mean(x for x, a in zip(xs, y, strict=True) if a) - mean(
        x for x, a in zip(xs, y, strict=True) if not a
    )


def copied_pair(v):
    """Order is x0y0, x0y1, x1y0, x1y1."""
    a, b, c, d = v
    return {"display_match": ((a - c) + (d - b)) / 2, "own_pair": (a + d) / 2}


def contrast(v):
    assert set(v) in ({PRE, *CELLS}, {PRE, *ARM})
    result = {
        t: sum(x * v[m] for m, x in zip(CELLS, coeff, strict=True))
        for t, coeff in COEFFICIENTS.items()
    }
    result["U-M"] = v["U"] - v["M"]
    result.update({m + "-pre": v[m] - v[PRE] for m in v if m != PRE})
    if "T" in v:
        for a, b in ("TR", "RS", "TS"):
            result[f"{a}-{b}"] = v[a] - v[b]
    assert abs(result["S-W"] - result["full"] - result["other"]) < 1e-12
    return result


def step_rows(step, data, audit, first, failed, ref):
    by = data["values"]
    assert set(by) == set(data["copies"]) == {PRE, *data["stats"]}
    selected = {key(r): r for r in ref["obs"]}
    assert ("T" in by) == bool(selected)
    observed = set()
    for ident, spec in enumerate(data["specs"]):
        k, v = key(spec)
        kind = spec["kind"]
        g = audit[step, k, v]
        assert all(spec[t] == g[t] for t in ("shown", "joint"))
        f = (step, k, v) in failed
        assert f == (kind == "tie_rejected")
        hit = (k, v) in selected
        assert spec["history"] == (f and (k, v) in first)
        if hit:
            assert spec["history"]
            observed.add((k, v))
        hist = first[k, v] if spec["history"] else {}
        if f:
            evt = failed[step, k, v]
            assert int(evt["covered"]) == int(spec["history"])
        else:
            evt = {}
        meta = dict(
            step=step,
            id=k,
            show=v,
            kind=kind,
            four_literals=int(evt["direct"] == "4") if f else "",
            archive=int(spec["history"]),
            selected=int(hit),
            prior_strict=hist.get("strict", ""),
            prior_small=hist.get("small", ""),
            prior_verified=hist.get("intersection", ""),
        )
        for i, temp in enumerate(TEMPS):
            scores = {m: [r[i] for r in xs[ident]] for m, xs in by.items() if xs[ident]}
            assert all(len(r) == 4 + int(bool(hist)) for r in scores.values())
            assert ("T" in scores) == hit
            metrics = {}
            if f:
                metrics["current"] = {m: mean(z[:4]) for m, z in scores.items()}
                if hist:
                    metrics["historical"] = {m: z[4] for m, z in scores.items()}
                    metrics["historical_gap"] = {
                        m: z[4] - mean(z[:4]) for m, z in scores.items()
                    }
                if hit and i == 0:
                    for m in ("S", "R", "T", PRE):
                        r = selected[k, v]["pre" if m == PRE else m]
                        assert metrics["historical_gap"][m] == r["history"] - r["wrong"]
            else:
                for t, labels in g.items():
                    if labels and None not in labels and 0 < sum(labels) < 4:
                        metrics[t + "_gap"] = {
                            m: difference(z, labels) for m, z in scores.items()
                        }
                assert metrics
            for metric, vals in metrics.items():
                yield dict(
                    **meta,
                    temp=temp,
                    metric=metric,
                    **{m: vals.get(m, "") for m in (PRE, *ARM)},
                )
    assert observed == set(selected)
    vals = data["copies"]
    assert len(vals[PRE]) == 25
    for k in vals[PRE]:
        grouped = {m: copied_pair(x[k]) for m, x in vals.items()}
        for metric in grouped[PRE]:
            yield dict(
                step=step,
                id=k,
                show="",
                kind="dev_copy",
                four_literals="",
                archive="",
                selected=int(bool(selected)),
                prior_strict="",
                prior_small="",
                prior_verified="",
                temp=1.0,
                metric=metric,
                **{m: grouped[m][metric] if m in grouped else "" for m in (PRE, *ARM)},
            )


def strata(r):
    yield "all"
    if r["kind"] == "tie_rejected":
        yield "four_literals" if r["four_literals"] else "other_programs"
        if r["archive"]:
            yield "covered"
            for t in ("strict", "small", "verified"):
                yield "prior_" + t + "_" + r["prior_" + t]
            if r["selected"]:
                yield "selected"
        else:
            yield "uncovered"
    if r["kind"] == "dev_copy":
        yield "selected_steps" if r["selected"] else "no_priority"


def summary(rows):
    by_step = defaultdict(lambda: defaultdict(list))
    by_dev = defaultdict(list)
    for r in rows:
        vals = {k: r[k] for k in (PRE, *ARM) if r[k] != ""}
        diff = contrast(vals)
        copied = r["kind"] == "dev_copy"
        if copied and not r["selected"]:
            # The two replay selections then coincide. Neither equals S in general.
            diff["T-R"] = 0.0
        for label in strata(r):
            for c, d in diff.items():
                if (
                    not copied
                    and c in ("T-R", "T-S", "R-S", "R-pre", "T-pre")
                    and label != "selected"
                ):
                    continue
                if (
                    copied
                    and c in ("T-S", "R-S", "R-pre", "T-pre")
                    and label != "selected_steps"
                ):
                    continue
                k = (r["kind"], label, r["metric"], r["temp"], c)
                by_step[k][r["step"]].append(d)
                if copied and label != "no_priority":
                    by_dev[k, r["id"]].append(d)

    def base(k):
        return dict(
            zip(("kind", "subset", "metric", "temp", "contrast"), k, strict=True)
        )

    detail, totals = [], []
    for k, series in by_step.items():
        means = {s: mean(x) for s, x in series.items()}
        detail.extend(
            dict(**base(k), step=s, n=len(series[s]), delta=v) for s, v in means.items()
        )
        for lo, hi in [(301, 400), (301, 325), (326, 350), (351, 375), (376, 400)]:
            steps = [s for s in means if lo <= s <= hi]
            if not steps:
                continue
            x = [means[s] for s in steps]
            obs = [d for s in steps for d in series[s]]
            totals.append(
                dict(
                    **base(k),
                    start=lo,
                    end=hi,
                    steps=len(x),
                    visits=len(obs),
                    mean=mean(x),
                    median=median(x),
                    positive=sum(v > 0 for v in x),
                    negative=sum(v < 0 for v in x),
                    zero=x.count(0),
                    by_visit=mean(obs),
                )
            )
    dev = [
        dict(**base(k), id=q, steps=len(x), mean=mean(x))
        for (k, q), x in by_dev.items()
    ]
    return totals, detail, dev


def report():
    assert declared() == read(MANIFEST)
    meta = read(FOLDER / "summary.json")
    assert meta["exact"] and meta["manifest"] == sha(MANIFEST)
    assert meta["raw"] == read(OUT / "S/model-400.json")["raw"]
    batch, audit, first, failed = join_tests()
    previous = None
    rows, updates, scores = [], [], []
    counts = Counter()
    for step in range(FIRST, LAST + 1):
        path = FOLDER / f"step-{step}.json"
        assert sha(path) == meta["steps"][step - FIRST]
        data = read(path)
        # Only numerical log probabilities, score masks, software and batch hashes.
        # Re-encoding with the original indentation must match the step digests.
        assert set(data) == {
            "step",
            "stats",
            "source",
            "manifest",
            "specs",
            "values",
            "copies",
        }
        scores.append(data)
        assert data["source"] == batch[step - FIRST] and data["step"] == step
        assert data["manifest"] == sha(MANIFEST)
        if previous is not None:
            assert previous == data["copies"][PRE]
        previous = data["copies"]["S"]
        ref = read(LOCAL / f"step-{step}.json")
        assert ref["batch_sha"] == data["source"]
        counts.update(g["kind"] for g in data["specs"])
        counts.update(
            history=sum(g["history"] for g in data["specs"]),
            prior_steps=int(bool(ref["obs"])),
            prior_hits=len(ref["obs"]),
        )
        for m, st in data["stats"].items():
            updates.append(
                dict(
                    step=step,
                    arm=m,
                    active=st["active"],
                    updated=int(st["updated"]),
                    norm=st["norm"],
                )
            )
        rows.extend(step_rows(step, data, audit, first, failed, ref))
    assert counts == meta["counts"]
    totals, detail, dev = summary(rows)
    assert len([r for r in rows if r["metric"] == "historical_gap"]) == 254
    assert (
        len([r for r in rows if r["metric"] == "current" and r["four_literals"]]) == 684
    )
    assert len([r for r in rows if r["metric"] == "display_match"]) == 2500
    p = DEST / "logprobs.jsonl"
    jsonl(p, scores)
    paths = {"logprobs": sha(p)}
    for name, seq in [
        ("visits", rows),
        ("steps", detail),
        ("summary", totals),
        ("dev", dev),
        ("updates", updates),
    ]:
        p = DEST / f"{name}.csv"
        write_csv(p, seq, freeze=True)
        paths[name] = sha(p)
    save(DEST / "verified.json", dict(**meta, results=paths), freeze=True)
    for r in totals:
        if (r["start"], r["end"], r["temp"]) != (301, 400, 1):
            continue
        if r["subset"] == "all" and r["contrast"] in ("S-W", "full", "other", "T-R"):
            print(
                r["metric"],
                r["kind"],
                r["contrast"],
                r["visits"],
                r["steps"],
                round(r["mean"], 7),
                r["positive"],
                r["negative"],
            )


if __name__ == "__main__":
    report()
