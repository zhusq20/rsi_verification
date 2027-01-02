"""Paired late scoring contrasts, including both simple effects and the interaction."""

import argparse
from collections import Counter
import math
import numpy as np

from diagnostics import write_csv
from scoring_context import DEST, MANIFEST, NEW, ORIGINAL, REFERENCE, PILOT, verify
from freeze import OUT, P0, PREFIX
from selection import read, save, sha

ORDER = "WUMS"
MASK = OUT / "factorial-review"
COEFFICIENTS = {
    "S-W": (-1, 0, 0, 1),
    "U-W": (-1, 1, 0, 0),
    "S-M": (0, 0, -1, 1),
    "full": (-0.5, 0.5, -0.5, 0.5),
    "M-W": (-1, 0, 1, 0),
    "S-U": (0, -1, 0, 1),
    "other": (-0.5, -0.5, 0.5, 0.5),
    "interaction": (1, -1, -1, 1),
    "U-M": (0, 1, -1, 0),
}


def mask(items):
    from behavior import audit
    from minimum_trace import complete_minima

    MASK.mkdir(exist_ok=True)
    prior = {}
    for file in (
        P0 / "results/decisions.json",
        P0 / "four_way/auxiliary.json",
        P0 / "bd_replications/review.json",
        PILOT / "review.json",
        *([REFERENCE / "review.json"] if not ORIGINAL else []),
    ):
        for h, r in read(file).items():
            assert h not in prior or prior[h] == r
            prior[h] = r
    save(MASK / "decisions.json", prior, freeze=True)
    d = DEST / "review.json"
    if not d.exists():
        save(d, {})
    choices = read(d)
    assert not set(choices) & set(prior)
    save(MASK / "auxiliary.json", choices)
    evidence = audit(items, MASK)
    complete_minima({**prior, **choices}, MASK, evidence)
    for f in (
        PILOT / "evidence.json",
        *([REFERENCE / "evidence.json"] if not ORIGINAL else []),
        P0 / "bd_replications/evidence.json",
        P0 / "four_way/evidence.json",
    ):
        reference = read(f)
        for k in reference.keys() & items.keys():
            assert evidence[k]["state"] == reference[k]["state"]
    print("active masked review", Counter(r["state"] for r in evidence.values()))
    print("pending", [h[:10] for h, r in evidence.items() if r["state"] == "pending"])
    return evidence


def effects(data, group, metrics):
    ids = [[r["id"] for r in data[m]] for m in ORDER]
    n = len(ids[0])
    assert n > 0 and len(set(ids[0])) == n and all(k == ids[0] for k in ids)
    vals = np.array([[[r[k] for k in metrics] for r in data[m]] for m in ORDER], float)
    coeff = np.array(list(COEFFICIENTS.values()))
    delta = np.einsum("am,mij->iaj", coeff, vals)
    scale = np.array([1 if k == "length" else 100 for k in metrics])
    delta *= scale
    assert np.allclose(delta[:, 0], delta[:, 3] + delta[:, 6])
    assert np.allclose(delta[:, 2] - delta[:, 1], delta[:, 7])
    assert np.allclose(delta[:, 5] - delta[:, 4], delta[:, 7])
    assert np.allclose(delta[:, 8], delta[:, 3] - delta[:, 6])
    d = delta.reshape(n, -1)
    rng = np.random.default_rng(42200)
    draws = []
    for _ in range(40):
        ix = rng.integers(n, size=(500, n))
        counts = np.bincount(
            (ix + n * np.arange(500)[:, None]).ravel(), minlength=500 * n
        ).reshape(500, n)
        draws.append((counts @ d) / n)
    lo, hi = np.percentile(np.vstack(draws), [2.5, 97.5], axis=0)
    values = []
    for j, name in enumerate(COEFFICIENTS):
        for k, m in enumerate(metrics):
            col = j * len(metrics) + k
            x = d[:, col]
            plus = int((x > 0).sum())
            minus = int((x < 0).sum())
            p = ""
            if name in ("S-W", "U-W", "S-M", "M-W", "S-U") and m in (
                "confirmed",
                "strict",
            ):
                nd = plus + minus
                p = min(
                    1,
                    2
                    * sum(math.comb(nd, i) for i in range(min(plus, minus) + 1))
                    / 2**nd,
                )
            values.append(
                dict(
                    stratum=group,
                    contrast=name,
                    metric=m,
                    n=n,
                    diff=x.mean(),
                    lo=lo[col],
                    hi=hi[col],
                    higher=plus,
                    lower=minus,
                    exact_p=p,
                )
            )
    return values


def report_one(name, rows):
    from report_replay import PASS_METRICS, PAIR_METRICS

    behavior = name == "behavior"
    metrics = (
        PAIR_METRICS
        + ("both_valid", "both_solved", "lost_invalid", "confirmed_or_unclear")
        if behavior
        else PASS_METRICS
    )
    if behavior:
        for rs in rows.values():
            for r in rs:
                r["both_solved"] = int(r["pair_all"] == 1)
                r["lost_invalid"] = int(r["initial"] and not r["both_valid"])
                r["confirmed_or_unclear"] = r["confirmed"] + r["unclear"]
    contrasts = effects(rows, "all", metrics)
    totals = []
    for label, f in [("all", lambda r: True)] + (
        [
            ("initial", lambda r: r["initial"]),
            ("remaining", lambda r: not r["initial"]),
            ("valid", lambda r: r["common_valid"]),
        ]
        if behavior
        else []
    ):
        subset = {m: [r for r in rs if f(r)] for m, rs in rows.items()}
        if label != "all":
            if label == "valid" and not subset["A"]:
                continue
            if label in ("initial", "remaining"):
                assert len(subset["A"]) == ({"initial": 25, "remaining": 52}[label])
            contrasts.extend(effects(subset, label, metrics))
        for m, rs in subset.items():
            sums = {k: sum(z[k] for z in rs) for k in metrics}
            for k in metrics:
                if k == "length":
                    sums[k] /= len(rs)
                if k.startswith("pair_"):
                    sums[k] = int(sums[k] * 2)
            if behavior:
                sums.update(
                    retained=sum(z["retained"] for z in rs),
                    new=sum(z["new"] for z in rs),
                )
            totals.append(dict(stratum=label, model=m, n=len(rs), **sums))
    write_csv(
        DEST / f"{name}.csv",
        [dict(model=m, **r) for m, rs in rows.items() for r in rs],
        freeze=True,
    )
    write_csv(DEST / f"{name}-summary.csv", totals, freeze=True)
    write_csv(DEST / f"{name}-contrasts.csv", contrasts, freeze=True)
    print(name, [(r["model"], r[metrics[0]]) for r in totals if r["stratum"] == "all"])
    print(
        [
            r
            for r in contrasts
            if r["stratum"] == "all"
            and r["metric"] == metrics[0]
            and r["contrast"] in ("S-W", "full", "other", "interaction")
        ]
    )


def report(panel, action):
    from report_replay import collect, annotate

    verify()
    arms = ("A" if ORIGINAL or panel == "original" else "") + ORDER
    full, paired, items = collect(panel, arms)
    if action == "mask":
        assert panel == "original"
        mask(items)
        return
    manifest = dict(plan=sha(MANIFEST), models={}, files={})
    for arm in arms:
        folder = (
            PREFIX / "evaluation/A-300"
            if arm == "A" and panel == "original"
            else OUT / panel / arm
        )
        meta = dict(
            identity=read(folder / "identity.json"),
            summary_sha=sha(folder / "summary.json"),
        )
        if arm in NEW or (folder / "regrade.json").is_file():
            meta.update(recheck=read(folder / "regrade.json"))
            assert meta["recheck"]["summary_sha"] == meta["summary_sha"]
        manifest["models"][arm] = meta
    if paired:
        evidence = read(MASK / "evidence.json")
        assert set(items) == set(evidence)
        assert read(DEST / "review.json") == read(MASK / "auxiliary.json")
        annotate(paired, evidence)
        save(DEST / "evidence.json", evidence, freeze=True)
        report_one("behavior", paired)
    report_one(panel, full)
    for ident in [panel, "behavior"] if paired else [panel]:
        manifest["files"].update({f.name: sha(f) for f in DEST.glob(ident + "*.csv")})
    save(DEST / f"{panel}-manifest.json", manifest, freeze=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("action", choices=("mask", "recheck", "report"))
    p.add_argument("--panel", choices=("original", "supplement"), default="original")
    p.add_argument("--arms", default="".join(NEW))
    a = p.parse_args()
    DEST.mkdir(exist_ok=True, parents=True)
    if a.action == "recheck":
        from report_replay import recheck

        assert set(a.arms) <= set(NEW)
        recheck(a.arms, a.panel)
    else:
        report(a.panel, a.action)
