"""Compute equal-weight contrasts by task, retaining both displays and all seeds."""

import csv
import sys
from io import StringIO
import numpy as np
from replica import BASE, RX, HERE, RUNS, ENDPOINTS
from io_rx import roster, questions
from selection import read, records, save_text, sha, save
from audit_training import RESULTS

ROOT = HERE.parents[1]
SEEDS = (42, 142, 242)
PANELS = ("p0", "cf", "supp")
COMPARISONS = (("WS", "Skip-S"), ("WS", "SS"), ("Skip-S", "SS"))


def export(filename, rows):
    buf = StringIO()
    w = csv.DictWriter(buf, list(rows[0]))
    w.writeheader()
    w.writerows(rows)
    save_text(RESULTS / filename, buf.getvalue().replace("\r\n", "\n"), freeze=True)


def source(seed, arm, panel):
    if seed == 42:
        if panel == "cf":
            folder = BASE / "evaluation" / arm
            assert (
                read(folder / "summary.json")
                == read(HERE.parent / "history_repair/results/manifest.json")[
                    "predictions"
                ][arm]
            )
        else:
            folder = (RX if panel == "p0" else RX / "supplement") / "eval" / f"p0_{arm}"
            assert (
                sha(folder / "summary.json")
                == read(HERE.parent / "relapse/results/checks.json")[
                    str(folder.relative_to(ROOT) / "summary.json")
                ]
            )
    else:
        root = RUNS / f"p0-codecontests-replay-repair02-s{seed}"
        folder = root / "eval" / f"{panel}_{arm}"
        info = read(folder / "identity.json")
        assert info == dict(
            name=f"{panel}_{arm}",
            seed=seed,
            model=sha(root / arm / "model-400.json"),
            plan=sha(root / "evaluation-plan.json"),
        )
        receipt = read(folder / "summary.json")
        assert (
            receipt["identity"] == sha(folder / "identity.json")
            and receipt["plan"] == info["plan"]
        )
        assert read(root / "evaluation-plan.json")["training"] == sha(
            root / "plan.json"
        )
    return folder


def load_rows(seed, arm, panel, qs):
    path = source(seed, arm, panel)
    summary = read(path / "summary.json")
    assert sha(path / "results.jsonl") == summary["digest"]
    rows = records(path / "results.jsonl")
    by = {r["id"]: r for r in rows}
    assert len(by) == summary["n"] == len(rows)
    if seed != 42 or panel != "cf":
        assert len(by) == len(qs)
    out = {}
    for q in qs:
        k = q["id"]
        r = by[k]
        assert r["slot"] == r["seed"] == 0
        tests = r["tests"]
        m = len(q["examples"])
        assert r["public_count"] == m
        assert len(tests) in (0, m + len(q["hidden"]))
        assert r["valid"] == bool(tests) and (r["stopped"] or not tests)
        assert r["W"] == (set(tests[:m]) == {"pass"}) and r["T"] == (
            set(tests) == {"pass"}
        )
        out[k] = {
            x: r[x] for x in ["tests", "W", "T", "public_count", "stopped", "valid"]
        }
    return out, summary["digest"]


def p0(q, r):
    t = r["tests"]
    wrong = "wrong" in t[3:]
    both = int(wrong and t[:2] == ["pass", "pass"])
    mixed = int(wrong and t[q["anchor"]] == t[2] == "pass")
    return dict(
        premium=both - mixed,
        both_error=both,
        cross_error=mixed,
        alltests=int(r["T"]),
        invalid=int(not r["valid"]),
        cut=int(not r["stopped"]),
        first_error=int(wrong and t[0] == "pass"),
        second_error=int(wrong and t[1] == "pass"),
        explicit=int(wrong and t[:3] == ["pass", "pass", "wrong"]),
    )


def single(r):
    t = r["tests"]
    wrong = "wrong" in t[2:]
    a = int(wrong and t[0] == "pass")
    b = int(wrong and t[1] == "pass")
    return dict(
        risk=a - b,
        visible_wrong=a,
        other_wrong=b,
        pair_invalid=int(not r["valid"]),
        pair_cut=int(not r["stopped"]),
    )


def full(r):
    return dict(
        solved=int(r["T"]),
        public=int(r["W"]),
        public_wrong=int(r["W"] and "wrong" in r["tests"][r["public_count"] :]),
        invalid=int(not r["valid"]),
        cut=int(not r["stopped"]),
    )


def metrics(panel, tasks, rows):
    out = []
    for q in tasks:
        key = q["id"]
        z = [rows[f"{key}-{j}"] for j in range(2)]
        ab = [single(r) if panel == "cf" else p0(q, r) for r in z]
        d = {k: (ab[0][k] + ab[1][k]) / 2 for k in ab[0]}
        if panel == "cf":
            d.update(full(rows[key + "-full"]))
        out.append(d)
    return out


def check42(panel, arm, tasks, values):
    # Check every seed 42 question against the preexisting tables, not just its mean.
    if panel == "cf":
        path = HERE.parent / "history_repair/results"
        expected = {q["id"]: {} for q in tasks}
        for name in ["paired.csv", "full.csv"]:
            f = path / name
            assert sha(f) == read(path / "checks.json")[name]
            with f.open() as inp:
                for r in csv.DictReader(inp):
                    if r["arm"] != arm or r["panel"] != "cf":
                        continue
                    names = (
                        [
                            "risk",
                            "visible_wrong",
                            "other_wrong",
                            "pair_invalid",
                            "pair_cut",
                        ]
                        if name == "paired.csv"
                        else list(
                            full(
                                dict(T=False, W=False, valid=False, stopped=True)
                            ).keys()
                        )
                    )
                    for k in names:
                        expected[r["id"]][k] = float(r[k.removeprefix("pair_")])
    else:
        path = HERE.parent / "relapse/results"
        f = (path if panel == "p0" else path / "supplement") / "p0_prompt.csv"
        assert sha(f) == read(path / "checks.json")[str(f.relative_to(ROOT))]
        with f.open() as inp:
            table = {
                (r["id"], int(r["display"])): r
                for r in csv.DictReader(inp)
                if r["arm"] == arm
            }
        expected = {
            q["id"]: {
                k: sum(int(table[q["id"], j][k]) for j in range(2)) / 2
                for k in values[0]
            }
            for q in tasks
        }
    for q, v in zip(tasks, values, strict=True):
        assert expected[q["id"]] == v, (arm, q["id"], expected[q["id"]], v)


def analyze(panel, seeds, files):
    tasks = roster(panel)
    qs = questions(panel, "questions")
    n = len(tasks)
    frame = []
    mat = {}
    for seed in seeds:
        mat[seed] = {}
        for arm in ENDPOINTS:
            rows, digest = load_rows(seed, arm, panel, qs)
            vals = metrics(panel, tasks, rows)
            files[f"{seed}/{panel}/{arm}"] = digest
            if seed == 42:
                check42(panel, arm, tasks, vals)
            for q, v in zip(tasks, vals, strict=True):
                frame.append(
                    dict(
                        seed=seed,
                        arm=arm,
                        id=q["id"],
                        cf_id=q["cf_id"],
                        rating=q["rating"],
                        **v,
                    )
                )
            mat[seed][arm] = np.asarray([list(v.values()) for v in vals])
        print("checked", panel, seed, n, flush=True)
    names = list(vals[0])
    if len(seeds) == 1:
        return
    export(f"by_task_{panel}.csv", frame)
    rates = []
    stats = []
    rng = np.random.default_rng(420102)
    counts = rng.multinomial(n, np.full(n, 1 / n), size=20000)
    weight = counts.astype(float) / n
    for group, ids in [(str(s), [s]) for s in seeds] + [
        ("new", [142, 242]),
        ("all", seeds),
    ]:
        mean = {a: np.mean([mat[s][a] for s in ids], axis=0) for a in ENDPOINTS}
        for a in ENDPOINTS:
            for k, x in zip(names, mean[a].T, strict=True):
                rates.append(
                    dict(
                        panel=panel,
                        seeds=group,
                        arm=a,
                        n=n,
                        metric=k,
                        percent=round(x.mean() * 100, 6),
                    )
                )
        for a, b in COMPARISONS:
            d = mean[a] - mean[b]
            est = d.mean(axis=0) * 100
            low, high = np.quantile(weight @ d, [0.025, 0.975], axis=0) * 100
            for i, k in enumerate(names):
                stats.append(
                    dict(
                        panel=panel,
                        seeds=group,
                        a=a,
                        b=b,
                        metric=k,
                        n=n,
                        delta_pp=round(est[i], 6),
                        low=round(low[i], 6),
                        high=round(high[i], 6),
                        higher=int((d[:, i] > 0).sum()),
                        tied=int((d[:, i] == 0).sum()),
                        lower=int((d[:, i] < 0).sum()),
                    )
                )
    return rates, stats


def main():
    files = {}
    rates = []
    stats = []
    check = "--check42" in sys.argv
    for panel in PANELS:
        result = analyze(panel, [42] if check else SEEDS, files)
        if not check:
            r, t = result
            rates += r
            stats += t
    if check:
        return
    export("rates.csv", rates)
    export("contrasts.csv", stats)
    save(
        RESULTS / "measurements.json",
        dict(
            results=files,
            script=sha(__file__),
            tables={
                f: sha(RESULTS / f)
                for f in [
                    "rates.csv",
                    "contrasts.csv",
                    *[f"by_task_{p}.csv" for p in PANELS],
                ]
            },
        ),
        freeze=True,
    )
    for r in stats:
        if (r["a"], r["b"]) == COMPARISONS[0] and r["metric"] in (
            "premium",
            "risk",
            "solved",
        ):
            print(
                r["panel"], r["metric"], r["seeds"], r["delta_pp"], r["low"], r["high"]
            )


if __name__ == "__main__":
    main()
