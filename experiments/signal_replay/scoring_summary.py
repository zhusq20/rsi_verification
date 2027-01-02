"""Pair questions across W, U, M, S and continuation seeds, then resample questions."""

import argparse
from collections import defaultdict
from statistics import mean

import numpy as np

from diagnostics import RESULTS, table, write_csv
from factorial_cases import METRICS as DEVELOPMENT
from factorial_report import ORDER, COEFFICIENTS
from report_replay import PAIR_METRICS, PASS_METRICS
from selection import read, save, sha
from train_probe import ALL, split

ROOT = RESULTS / "scoring"
SEEDS = (42, 142, 242)
PANELS = ("behavior", "original", "supplement", "probe")
BEHAVIOR = PAIR_METRICS + (
    "both_valid",
    "both_solved",
    "lost_invalid",
    "confirmed_or_unclear",
    "retained",
    "new",
)
SUITE = PASS_METRICS + DEVELOPMENT[1:]
SCALING = {"length": 1}
DRAW_SEED = 42200


def input_files(panel, seed):
    src = RESULTS / f"factorial-{seed}"
    if panel == "probe":
        base = RESULTS / "train-small/probe"
        paths = (
            [base / arm / "scores.csv" for arm in ("ASRT", "WUM")]
            if seed == 42
            else [base / f"s{seed}/SWUM/scores.csv"]
        )
        for path in paths:
            assert sha(path) == read(path.with_suffix(".json"))["file"]
            assert (
                sha(path.parent / "sources.json")
                == read(path.with_suffix(".json"))["source"]
            )
        return paths
    primary = src / (panel + ".csv")
    meta = "original" if panel == "behavior" else panel
    reference = read(src / f"{meta}-manifest.json")
    assert reference["files"][primary.name] == sha(primary)
    if panel == "behavior":
        return [primary]
    return [primary, src / f"development/{panel}/programs.csv"]


def load_panel(panel, paths):
    if panel == "probe":
        raw = [r for p in paths for r in table(p) if r["model"] in ORDER]
        for r in raw:
            for k in (*ALL, "show"):
                r[k] = int(r[k])
        assert len(raw) == 3200
        for label, g, metrics in split(raw):
            yield label, g, metrics
        return
    data = [r for r in table(paths[0]) if r["model"] in ORDER]
    if panel == "behavior":
        assert len(data) == 308
        for r in data:
            r["show"] = -1
            for k in (*BEHAVIOR, "initial"):
                r[k] = float(r[k])
            assert r["retained"] + r["new"] == r["confirmed"]
        yield "all", data, BEHAVIOR
        for label, n in (("initial", 25), ("remaining", 52)):
            g = [r for r in data if bool(r["initial"]) == (label == "initial")]
            assert len(g) == n * 4
            yield label, g, BEHAVIOR
        return
    add = {(r["model"], r["id"]): r for r in table(paths[1])}
    assert len(data) == len(add) == (214 if panel == "original" else 256) * 4
    for r in data:
        z = add.pop((r["model"], r["id"]))
        assert z["strict"] == r["strict"]
        r.update(z)
        r["show"] = -1
        for k in SUITE:
            r[k] = float(r[k])
        assert r["intersection"] == r["constructed"] * r["expanded"] <= r["strict"]
    yield "all", data, SUITE


def clustered(values, denominator, draws=20000):
    """Identical bootstrap draw for all estimands and seeds with the same ordered IDs."""
    n, c = values.shape
    assert len(denominator) == n and (denominator > 0).all() and draws % 500 == 0
    rng = np.random.default_rng(DRAW_SEED)
    out = np.empty((draws, c))
    for start in range(0, draws, 500):
        ix = rng.integers(n, size=(500, n))
        counts = np.bincount(
            (ix + n * np.arange(500)[:, None]).ravel(), minlength=500 * n
        ).reshape(500, n)
        out[start : start + 500] = (counts @ values) / (counts @ denominator)[:, None]
    return np.percentile(out, [2.5, 97.5], axis=0)


def vectors(rows, metrics):
    # Preserve each panel's original question order for exact reproduction
    # of the published per-seed bootstrap. The training probe uses sorted IDs.
    keys = list(dict.fromkeys((r["id"], r["show"]) for r in rows))
    if "bank" in rows[0] or "stratum" in rows[0]:
        keys.sort()
    ids = list(dict.fromkeys(k for k, _ in keys))
    n = len(ids)
    mapping = {k: i for i, k in enumerate(ids)}
    idx = [mapping[k] for k, v in keys]
    sizes = np.bincount(idx)
    by = {(r["model"], r["id"], r["show"]): r for r in rows}
    assert len(rows) == len(by) == len(keys) * 4
    scores = np.zeros((n, len(ORDER), len(metrics)), dtype=float)
    for i, m in enumerate(ORDER):
        v = [[by[m, k, j][t] for t in metrics] for k, j in keys]
        np.add.at(scores[:, i, :], idx, v)
    assert np.isfinite(scores).all()
    return keys, ids, sizes, scores


def combine(panel, label, samples, draws=20000):
    weights = np.array(list(COEFFICIENTS.values()), dtype=float)
    matrices = []
    for seed, (rows, metrics) in samples.items():
        keys, ids, sizes, scores = vectors(rows, metrics)
        if not matrices:
            frame = keys, metrics
        assert frame == (keys, metrics)
        matrices.append(scores)
    x = np.stack(matrices)
    scales = np.array([SCALING.get(k, 100) for k in metrics])
    delta = np.einsum("cm,snmk->snck", weights, x) * scales
    assert np.allclose(delta[:, :, 0], delta[:, :, 3] + delta[:, :, 6])
    assert np.allclose(delta[:, :, 8], delta[:, :, 3] - delta[:, :, 6])
    assert np.allclose(delta[:, :, 7], delta[:, :, 2] - delta[:, :, 1])
    mean_x = x.mean(axis=0)
    mean_d = delta.mean(axis=0)
    n = int(sizes.sum())
    assert n == len(keys)
    pts = mean_d.sum(axis=0) / n
    lo, hi = clustered(mean_d.reshape(len(ids), -1), sizes, draws)
    lo, hi = lo.reshape(pts.shape), hi.reshape(pts.shape)
    common = dict(
        panel=panel,
        group=label,
        seeds="-".join(map(str, samples)),
        n_seeds=len(samples),
        units=n,
        questions=len(ids),
    )
    totals, changes, first = [], [], []
    for m, name in enumerate(ORDER):
        for j, metric in enumerate(metrics):
            per_seed = x[:, :, m, j].sum(axis=1)
            totals.append(
                dict(
                    **common,
                    model=name,
                    metric=metric,
                    sum=float(per_seed.sum()),
                    denominator=n * len(samples),
                    value=float(per_seed.mean() * scales[j] / n),
                )
            )
            assert np.isclose(mean_x[:, m, j].sum(), per_seed.mean())
    for c, name in enumerate(COEFFICIENTS):
        for j, metric in enumerate(metrics):
            v = delta[:, :, c, j].sum(axis=1) / n
            focus = mean_d[:, c, j]
            changes.append(
                dict(
                    **common,
                    contrast=name,
                    metric=metric,
                    diff=pts[c, j],
                    lo=lo[c, j],
                    hi=hi[c, j],
                    higher=int((focus > 0).sum()),
                    lower=int((focus < 0).sum()),
                    tied=int((focus == 0).sum()),
                    min_seed=v.min(),
                    max_seed=v.max(),
                    **{f"s{s}": val for s, val in zip(samples, v, strict=True)},
                )
            )
    for i, k in enumerate(ids):
        first.append(
            dict(
                **common,
                id=k,
                observations=int(sizes[i]),
                metric=metrics[0],
                **{m: mean_x[i, j, 0] / sizes[i] for j, m in enumerate(ORDER)},
                **{c: mean_d[i, j, 0] / sizes[i] for j, c in enumerate(COEFFICIENTS)},
            )
        )
    return totals, changes, first


def matched(panel, seeds, draws=20000):
    groups = defaultdict(dict)
    files = {}
    for seed in seeds:
        paths = input_files(panel, seed)
        for f in paths:
            files[str(f.relative_to(RESULTS))] = sha(f)
        for label, rows, metrics in load_panel(panel, paths):
            groups[label][seed] = rows, metrics
    totals, changes, questions = [], [], []
    for label, group in groups.items():
        assert list(group) == list(seeds)
        a, b, c = combine(panel, label, group, draws)
        totals.extend(a)
        changes.extend(b)
        questions.extend(c)
    return files, totals, changes, questions


def compare_individual(panel, seed, values):
    src = RESULTS / f"factorial-{seed}"
    t = RESULTS / "train-small/probe"
    if panel == "probe":
        paths = [
            (t / ("WUM" if seed == 42 else f"s{seed}/SWUM") / "contrasts.csv", "group")
        ]
    else:
        paths = [(src / f"{panel}-contrasts.csv", "stratum")]
        if panel != "behavior":
            paths.append((src / f"development/{panel}/contrasts.csv", None))
    ref = {(r["group"], r["contrast"], r["metric"]): r for r in values}
    seen = set()
    for p, key in paths:
        for r in table(p):
            tag = r[key] if key else "all"
            if tag == "valid":
                continue
            z = ref[tag, r["contrast"], r["metric"]]
            assert abs(z["diff"] - float(r["diff"])) < 1e-9
            if tag != "valid":
                assert abs(z["lo"] - float(r["lo"])) < 1e-8
                assert abs(z["hi"] - float(r["hi"])) < 1e-8
            seen.add((tag, r["contrast"], r["metric"]))
    assert len(seen) == sum(1 for r in values if r["metric"] not in ("retained", "new"))


def run(panel, seeds):
    files, totals, changes, questions = matched(panel, seeds)
    if len(seeds) == 1:
        compare_individual(panel, seeds[0], changes)
    dst = ROOT / "-".join(map(str, seeds)) / panel
    manifest = dict(
        panel=panel,
        inputs=files,
        seeds=list(seeds),
        repeats=20000,
        bootstrap=DRAW_SEED,
        order=ORDER,
        coefficients=COEFFICIENTS,
        outputs={},
    )
    for key, seq in (
        ("summary", totals),
        ("contrasts", changes),
        ("by-question", questions),
    ):
        p = dst / (key + ".csv")
        write_csv(p, seq, freeze=True)
        manifest["outputs"][key] = sha(p)
    save(dst / "analysis.json", manifest, freeze=True)
    for r in changes:
        if (
            r["group"] == "all"
            and r["metric"] == questions[0]["metric"]
            and r["contrast"] in ("S-W", "full", "other", "interaction", "U-M")
        ):
            print(
                panel,
                r["seeds"],
                r["metric"],
                r["contrast"],
                *(round(r[k], 3) for k in ("diff", "lo", "hi")),
                flush=True,
            )


def logs(seeds):
    totals = []
    for seed in seeds:
        path = RESULTS / f"factorial-{seed}/training-summary.csv"
        rows = table(path)
        assert {r["model"] for r in rows} == set(ORDER)
        for r in rows:
            totals.append(dict(seed=seed, **r))
    by = []
    for m in ORDER:
        g = [r for r in totals if r["model"] == m]
        by.append(
            dict(
                model=m,
                seeds=len(g),
                **{
                    k: mean(float(r[k]) for r in g)
                    for k in g[0]
                    if k not in ("seed", "model")
                },
            )
        )
    dst = ROOT / "-".join(map(str, seeds))
    write_csv(dst / "training.csv", totals, freeze=True)
    write_csv(dst / "training-mean.csv", by, freeze=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--seeds", nargs="+", type=int, choices=SEEDS, default=list(SEEDS))
    p.add_argument(
        "--panels",
        nargs="+",
        choices=[*PANELS, "training"],
        default=["training", *PANELS],
    )
    args = p.parse_args()
    assert args.seeds == sorted(set(args.seeds))
    for tag in args.panels:
        if tag == "training":
            logs(args.seeds)
        else:
            run(tag, args.seeds)
