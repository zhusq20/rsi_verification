"""Compare the same 420 history entries using small constructed cases outside training."""

from collections import Counter, defaultdict
import math
import numpy as np

from bank_extended import DEST, inputs, program_groups
from diagnostics import RESULTS, SCORES, labels, table, write_csv
from selection import records, save, sha
from freeze import HERE

OLD = RESULTS / "legal/all"
METRICS = (
    "strict",
    "public",
    "small",
    "public_small",
    "intersection",
    "wrong",
    "runtime",
    "timeout",
)


def all_rows():
    cases = inputs()
    bank = program_groups()
    old = labels()
    n_public = {r["id"]: int(r["public_n"]) for r in table(RESULTS / "bank.csv")}
    assert set(bank) == set(old)
    first = {k: dict(g[0]) for k, g in bank.items()}
    statuses = {r["program"]: r["statuses"] for r in table(DEST / "checks.csv")}
    previous = {
        r["program"]: r["statuses"] for r in table(RESULTS / "legal/choices.csv")
    }
    for h, v in previous.items():
        assert statuses[h] == v
    public = {r["id"]: int(r["public_checked"]) for r in table(OLD / "methods.csv")}
    public.update({r["id"]: int(r["checked"]) for r in table(DEST / "methods.csv")})
    excluded = {
        r["id"] for r in table(RESULTS / "validity/source.csv") if int(r["flag"])
    }
    new = Counter()
    distinct = defaultdict(list)
    for folder, label in [(OLD, "in_generated"), (DEST, "in_expanded")]:
        for r in records(folder / "cases.jsonl"):
            k = r["id"]
            assert r["index"] == new[k] + 1
            if not r[label]:
                distinct[k].append(new[k])
            new[k] += 1
    for key, r in first.items():
        k, v = key
        assert all(old[key][m] == r[m] for m in ("public", "strict"))
        s = statuses[r["program"]]
        assert len(s) == len(cases[k]) == new[k] + 8 * (k == "train706")
        assert bool(r["small"]) == (set(s) == {"P"})
        r.update(
            tests_new=new[k],
            nonoverlap=len(distinct[k]),
            passes=s.count("P"),
            unflagged=int(k not in excluded),
            checked=public[k],
            all_verified=int(n_public[k] == public[k]),
            nonoverlap_score=int(r["public"] and all(s[j] == "P" for j in distinct[k])),
            best_small=max(t["small"] for t in bank[key]),
            best_public_small=max(t["public_small"] for t in bank[key]),
            best_intersection=max(t["intersection"] for t in bank[key]),
        )
        for count in (5, 10):
            r[f"sample{count}"] = (
                r["public"] * math.comb(r["passes"], count) / math.comb(new[k], count)
                if new[k] >= count
                else ""
            )
    return first


def exposures(first):
    uniform = {k: 200 / len(first) for k in first}
    pairs = []
    for m in "ASRT":
        path = RESULTS / ("fixed-A" if m == "A" else "online-42-" + m)
        w = {
            (r["id"], int(r["show"])): float(r["target_expected"])
            for r in table(path / "prompt_weights.csv")
            if r["bank"] == "1"
        }
        assert set(w) == set(first) and math.isclose(sum(w.values()), 200)
        pairs.append((m, w, uniform))
    actual = defaultdict(Counter)
    for r in table(SCORES / "replays.csv"):
        actual[r["model"]][r["id"], int(r["show"])] += 1
    assert all(sum(w.values()) == 200 for w in actual.values())
    pairs.append(("actual_TR", actual["T"], actual["R"]))
    return pairs


def scenarios(first):
    yield "all", list(first), METRICS + ("best_public_small", "best_intersection")
    for name, include, metric in [
        ("unflagged", lambda k, r: r["unflagged"], "public_small"),
        ("two_checked", lambda k, r: r["checked"] > 1, "public_small"),
        ("all_checked", lambda k, r: r["all_verified"], "public_small"),
        ("new_only", lambda k, r: r["tests_new"] > 0, "public_small"),
        ("nonoverlap", lambda k, r: r["nonoverlap"] > 0, "nonoverlap_score"),
        (
            "finite_removed",
            lambda k, r: k[0]
            not in {"train706", "train1601", "train2406", "train3887", "train4080"},
            "public_small",
        ),
        ("five", lambda k, r: r["tests_new"] >= 5, "sample5"),
        ("ten", lambda k, r: r["tests_new"] >= 10, "sample10"),
    ]:
        yield (
            name,
            [k for k, r in first.items() if include(k, r)],
            ("public_small", metric) if metric != "public_small" else (metric,),
        )


def paired(first, weights):
    for name, keys, metrics in scenarios(first):
        tasks = {k: i for i, k in enumerate(sorted({k[0] for k in keys}))}
        n = len(tasks)
        measures = [
            (model, left, right, metric)
            for model, left, right in weights
            for metric in metrics
        ]
        x = np.zeros((n, len(measures), 4))
        for j, (arm, left, right, metric) in enumerate(measures):
            for k in keys:
                a, b = left.get(k, 0), right.get(k, 0)
                score = first[k][metric]
                x[tasks[k[0]], j] += (a * score, a, b * score, b)
        compact = x.reshape(n, -1)
        rng = np.random.default_rng(42200)
        draws = []
        for _ in range(40):
            ids = rng.integers(n, size=(500, n))
            counts = np.bincount(
                (ids + n * np.arange(500)[:, None]).ravel(), minlength=500 * n
            ).reshape(500, n)
            y = (counts @ compact).reshape(500, -1, 4)
            assert (y[:, :, 1] > 0).all() and (y[:, :, 3] > 0).all()
            draws.append(100 * (y[:, :, 0] / y[:, :, 1] - y[:, :, 2] / y[:, :, 3]))
        lo, hi = np.percentile(np.vstack(draws), [2.5, 97.5], axis=0)
        for j, (arm, left, right, metric) in enumerate(measures):
            a, u, b, v = x[:, j].sum(axis=0)
            yield dict(
                subset=name,
                trajectory=arm,
                metric=metric,
                tasks=n,
                prompts=len(keys),
                target_n=u,
                uniform_n=v,
                target_pass=a,
                uniform_pass=b,
                target_pct=100 * a / u,
                uniform_pct=100 * b / v,
                pp=100 * (a / u - b / v),
                lo=lo[j],
                hi=hi[j],
            )


def visits(first):
    out = []
    actual = []
    for m in "ASRT":
        root = RESULTS / ("fixed-A" if m == "A" else "online-42-" + m)
        rows = table(root / "events.csv")
        matches = [first[r["id"], int(r["show"])] for r in rows if int(r["covered"])]
        out.append(
            dict(
                model=m,
                visits=len(rows),
                matched=len(matches),
                **{
                    k: sum(r[k] for r in matches)
                    for k in METRICS
                    + ("best_small", "best_public_small", "best_intersection")
                },
            )
        )
    picks = defaultdict(list)
    for r in table(SCORES / "replays.csv"):
        k = (r["id"], int(r["show"]))
        assert first[k]["step"] == int(r["source_step"]) and first[k]["slot"] == int(
            r["slot"]
        )
        picks[r["model"]].append((r["step"], k))
    for m in ("R", "T", "common", "R_only", "T_only"):
        z = (
            set(picks[m])
            if m in ("R", "T")
            else set(picks["R"]) & set(picks["T"])
            if m == "common"
            else set(picks[m[0]]) - set(picks["T" if m[0] == "R" else "R"])
        )
        actual.append(
            dict(
                group=m,
                slots=len(z),
                prompts=len({k for t, k in z}),
                questions=len({k[0] for t, k in z}),
                **{metric: sum(first[k][metric] for t, k in z) for metric in METRICS},
            )
        )
    return out, actual


def main():
    rows = all_rows()
    weights = exposures(rows)
    write_csv(DEST / "audit.csv", list(rows.values()), freeze=True)
    fixed, actual = visits(rows)
    assert fixed[0]["public_small"] == 149 and fixed[0]["best_public_small"] == 160
    write_csv(DEST / "requests.csv", fixed, freeze=True)
    write_csv(DEST / "actual.csv", actual, freeze=True)
    results = list(paired(rows, weights))
    write_csv(DEST / "contrasts.csv", results, freeze=True)
    print(*actual, sep="\n")
    for r in results:
        if r["metric"] in (
            "public_small",
            "sample5",
            "sample10",
            "nonoverlap_score",
        ) and (r["subset"] == "all" or r["trajectory"] == "A"):
            print(
                r["subset"],
                r["trajectory"],
                r["metric"],
                r["prompts"],
                *[
                    round(r[k], 2)
                    for k in ("uniform_pct", "target_pct", "pp", "lo", "hi")
                ],
            )
    save(
        DEST / "analysis.json",
        dict(
            plan=sha(HERE / "protocol/BANK_BALANCE_zh.md"),
            outputs={
                p.name: sha(p)
                for p in sorted(DEST.glob("*.csv"))
                if p.name
                in ("audit.csv", "requests.csv", "actual.csv", "contrasts.csv")
            },
        ),
        freeze=True,
    )


if __name__ == "__main__":
    main()
