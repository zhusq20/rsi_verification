"""Question-level summaries of finite-budget sampling on the original development panel."""

import math
from collections import defaultdict
from statistics import mean

import numpy as np

from diagnostics import table, write_csv
from selection import read, sha, save
from stochastic import DEST, MODELS, N, STREAM, CONFIG
from stochastic_check import eligibility

METRICS = ("strict", "replicated", "small", "expanded", "stress", "stable")
PAIRS = (
    ("S", "W"),
    ("T", "R"),
    ("S", "A300"),
    ("R", "S"),
    ("T", "S"),
    ("U", "W"),
    ("M", "W"),
    ("A300", "A200"),
)
K = (1, 4, 16)


def success(c, k, n=N):
    """Without replacement within the observed set of n draws. c are passes."""
    assert 0 <= c <= n and 1 <= k <= n
    return (math.comb(n, k) - math.comb(n - c, k)) / math.comb(n, k)


def score(r, primary, checks):
    out = {k: r[k] for k in ("model", "id", "version", "program", "stratum")}
    out.update(
        {
            k: int(r[k])
            for k in ("seed", "slot", "cutoff", "invalid", "tokens", "literal_end")
        }
    )
    h = r["program"]
    assert bool(h) != bool(out["invalid"])
    if not h:
        assert not out["literal_end"]
    orig = [z[h] if h else None for z in primary]
    extra = [z.get(h) for z in checks]
    assert all(v is None or v["id"] == r["id"] for v in orig + extra)
    a, b = [int(v["strict"]) if v else 0 for v in orig]
    assert all(bool(v) == bool(a or b) for v in extra)
    s, t = [int(v["small"]) if v else 0 for v in extra]
    x, y = [int(v["extra"]) if v else 0 for v in extra]
    checked = int(extra[0]["checked"]) if extra[0] else 0
    added = int(extra[0]["added"]) if extra[0] else 0
    out.update(
        strict=a,
        repeat=b,
        replicated=a * b,
        small=a * s * checked,
        expanded=a * x,
        stress=a * s * x * checked,
        stable=a * b * s * t * x * y * checked,
        no_small=a * (1 - checked),
        no_extra=a * (1 - added),
    )
    literal = 0
    if out["literal_end"]:
        v = int(out["version"])
        literal = int(orig[0][f"example_{v}"]) * (1 - int(orig[0][f"example_{1 - v}"]))
    out["literal"] = literal
    assert not (literal and out["strict"])
    return out


def data():
    meta = read(DEST / "checks.json")
    assert meta["source"] == sha(DEST / "eligible.json") and meta["stress"] == sha(
        DEST / "stress.csv"
    )
    assert meta["repeat"] == sha(DEST / "stress-repeat.csv")
    assert read(DEST / "audit-plan.json")["selection"] == sha(DEST / "identities.csv")
    _, keep = eligibility()
    tables = [
        [
            {r["program"]: r for r in table(DEST / (tag + suf + ".csv"))}
            for suf in ("", "-repeat")
        ]
        for tag in ("original", "stress")
    ]
    assert all(g.keys() == keep for g in tables[1])
    assert tables[0][0].keys() == tables[0][1].keys()
    source = table(DEST / "identities.csv")
    assert len(source) == len(MODELS) * N * 368
    assert {r["program"] for r in source if r["program"]} == tables[0][0].keys()
    return [score(r, *tables) for r in source]


def aggregate(rows):
    prompts = defaultdict(list)
    for r in rows:
        prompts[r["model"], r["id"], r["version"]].append(r)
    units = defaultdict(dict)
    for (m, q, v), g in prompts.items():
        g = sorted(g, key=lambda r: r["slot"])
        assert [r["slot"] for r in g] == list(range(N))
        assert (
            all(r["seed"] - r["slot"] == g[0]["seed"] for r in g)
            and STREAM <= g[0]["seed"] < STREAM + N * 368
        )
        z = dict(model=m, id=q, version=v, stratum=g[0]["stratum"], n=N)
        for k in (
            *METRICS,
            "repeat",
            "cutoff",
            "invalid",
            "tokens",
            "literal",
            "no_small",
            "no_extra",
        ):
            z[k] = sum(r[k] for r in g)
        z.update(
            distinct=len({r["program"] for r in g if r["program"]}),
            pass_distinct=len({r["program"] for r in g if r["strict"]}),
            stress_distinct=len({r["program"] for r in g if r["stress"]}),
        )
        units[m, q][v] = (z, g)
    out = []
    prob = []
    lit = []
    for (m, q), d in units.items():
        label = d["full"][0]["stratum"]
        paired = label != "full_only"
        assert set(d) == ({"full", "0", "1"} if paired else {"full"})
        x = dict(model=m, id=q, stratum=label)
        for name in METRICS:
            for mode, versions in [
                ("full", ("full",)),
                ("single", ("0", "1")),
                ("any", ("full", "0", "1")),
            ]:
                x[mode + "_" + name] = (
                    sum(d[v][0][name] for v in versions)
                    if paired or mode == "full"
                    else ""
                )
        out.append(x)
        if paired:
            a, b = [d[str(i)][1] for i in (0, 1)]
            c = [i["literal"] + j["literal"] for i, j in zip(a, b, strict=True)]
            left, right = [d[str(i)][0]["literal"] for i in (0, 1)]
            assert left + right == sum(c)
            lit.append(
                dict(
                    model=m,
                    id=q,
                    stratum=label,
                    draws=N,
                    first=left,
                    second=right,
                    one=c.count(1),
                    both=c.count(2),
                    either=N - c.count(0),
                    cross_both=left * right / (N * N),
                    cross_one=(left * (N - right) + right * (N - left)) / (N * N),
                )
            )
        for condition, versions in [("full", ("full",)), ("single", ("0", "1"))]:
            if condition == "single" and not paired:
                continue
            g = [d[v][0] for v in versions]
            z = dict(model=m, id=q, stratum=label, prompt=condition)
            for k in K:
                for name in METRICS:
                    z[f"{name}_{k}"] = mean(success(t[name], k) for t in g)
            for metric in (
                "invalid",
                "cutoff",
                "tokens",
                "literal",
                "no_small",
                "no_extra",
                "distinct",
            ):
                z[metric] = sum(t[metric] for t in g) / (N * len(g))
            prob.append(z)
    return [v[0] for d in units.values() for v in d.values()], out, prob, lit


def compare(prob):
    outputs = []
    stats = []
    for prompt in ("full", "single"):
        for cut, n in [
            ("all", 214 if prompt == "full" else 77),
            ("initial", 25),
            ("remaining", 52),
            ("full_only", 137),
        ]:
            if cut == "full_only" and prompt == "single":
                continue
            rows = {
                (r["model"], r["id"]): r
                for r in prob
                if r["prompt"] == prompt and (cut == "all" or r["stratum"] == cut)
            }
            ids = sorted({k for m, k in rows})
            assert len(rows) == n * len(MODELS) and len(ids) == n
            which = next(iter(rows.values()))
            columns = [
                k for k in which if k not in ("model", "id", "stratum", "prompt")
            ]
            raw = np.array(
                [[[rows[m, q][c] for c in columns] for m in MODELS] for q in ids]
            )
            av = raw.mean(axis=0)
            for i, m in enumerate(MODELS):
                stats.append(
                    dict(
                        prompt=prompt,
                        subset=cut,
                        model=m,
                        n=n,
                        **dict(zip(columns, av[i], strict=True)),
                    )
                )
            effect = np.stack(
                [raw[:, MODELS.index(a)] - raw[:, MODELS.index(b)] for a, b in PAIRS],
                axis=1,
            )
            scale = np.array([1 if c == "tokens" else 100 for c in columns])
            point = effect.mean(axis=0) * scale
            rng = np.random.default_rng(42200)
            draws = []
            for i in range(40):
                x = rng.integers(n, size=(500, n))
                w = np.bincount(
                    (x + np.arange(500)[:, None] * n).ravel(), minlength=500 * n
                ).reshape(500, n)
                rep = (w @ effect.reshape(n, -1)).reshape(
                    500, len(PAIRS), len(columns)
                ) / n
                draws.append(rep * scale)
            low, high = np.percentile(np.concatenate(draws), [2.5, 97.5], axis=0)
            for k, (a, b) in enumerate(PAIRS):
                for j, c in enumerate(columns):
                    obs = effect[:, k, j]
                    outputs.append(
                        dict(
                            prompt=prompt,
                            subset=cut,
                            contrast=a + "-" + b,
                            n=n,
                            metric=c,
                            diff=point[k, j],
                            lo=low[k, j],
                            hi=high[k, j],
                            higher=int(sum(obs > 0)),
                            lower=int(sum(obs < 0)),
                            tied=int(sum(obs == 0)),
                        )
                    )
    return stats, outputs


def available(questions, lit):
    counts = []
    literal = []
    for subset in ("initial", "remaining", "full_only", "all"):
        for m in MODELS:
            xs = [
                r
                for r in questions
                if (subset == "all" or r["stratum"] == subset) and r["model"] == m
            ]
            for prompt in ("full", "single", "any"):
                ys = [r for r in xs if prompt == "full" or r["stratum"] != "full_only"]
                if not ys:
                    continue
                for field in METRICS:
                    group = [r[prompt + "_" + field] for r in ys]
                    counts.append(
                        dict(
                            subset=subset,
                            prompt=prompt,
                            model=m,
                            metric=field,
                            n=len(ys),
                            tasks=sum(x > 0 for x in group),
                            successes=sum(group),
                            answers=N * len(ys) * dict(full=1, single=2, any=3)[prompt],
                        )
                    )
            literals = [
                r
                for r in lit
                if r["model"] == m and (r["stratum"] == subset or subset == "all")
            ]
            if literals:
                literal.append(
                    dict(
                        subset=subset,
                        model=m,
                        questions=len(literals),
                        pairs=len(literals) * N,
                        **{
                            k: sum(t[k] for t in literals)
                            for k in ("first", "second", "one", "both", "either")
                        },
                        cross_one=mean(t["cross_one"] for t in literals),
                        cross_both=mean(t["cross_both"] for t in literals),
                    )
                )
    return counts, literal


def initial(questions):
    d = {(r["model"], r["id"]): r for r in questions if r["stratum"] == "initial"}
    ids = sorted({k for m, k in d})
    assert len(ids) == 25
    transitions = []
    counts = []
    for check in METRICS:
        for prompt in ("full", "single", "any"):
            for a, b in PAIRS:
                diff = defaultdict(int)
                for k in ids:
                    x, y = [d[m, k][prompt + "_" + check] for m in (a, b)]
                    group = (
                        "both"
                        if x and y
                        else "gain"
                        if x
                        else "loss"
                        if y
                        else "neither"
                    )
                    diff[group] += 1
                    transitions.append(
                        dict(
                            id=k,
                            metric=check,
                            prompt=prompt,
                            contrast=a + "-" + b,
                            earlier200=d["A200", k][prompt + "_" + check],
                            start300=d["A300", k][prompt + "_" + check],
                            first=x,
                            second=y,
                            direction=group,
                        )
                    )
                counts.append(
                    dict(
                        metric=check,
                        prompt=prompt,
                        contrast=a + "-" + b,
                        **{z: diff[z] for z in ("both", "gain", "loss", "neither")},
                    )
                )
    return transitions, counts


def report():
    observations = data()
    prompts, questions, prob, literal = aggregate(observations)
    averages, effects = compare(prob)
    totals, behavior = available(questions, literal)
    changes, summary = initial(questions)
    outputs = dict(
        observations=observations,
        prompts=prompts,
        questions=questions,
        probabilities=prob,
        literal=literal,
        summary=averages,
        contrasts=effects,
        availability=totals,
        behavior=behavior,
        transitions=changes,
        flows=summary,
    )
    for name, rows in outputs.items():
        write_csv(DEST / (name + ".csv"), rows)
    save(
        DEST / "results.json",
        dict(
            config=sha(CONFIG),
            programs=sha(DEST / "audit-plan.json"),
            checks=sha(DEST / "checks.json"),
            hashes={k: sha(DEST / (k + ".csv")) for k in outputs},
        ),
    )
    for r in totals:
        if (
            r["subset"] == "initial"
            and r["metric"] in ("strict", "stable")
            and r["prompt"] in ("full", "any")
        ):
            print(r)
    for r in effects:
        if (
            r["prompt"] == "full"
            and r["subset"] == "all"
            and r["contrast"] in ("S-W", "T-R")
            and r["metric"] in ("strict_1", "strict_16", "stress_1", "stress_16")
        ):
            print(r)


if __name__ == "__main__":
    report()
