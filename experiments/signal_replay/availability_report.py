"""Independent attempts on identical prompts at seven fixed checkpoints."""

from collections import Counter, defaultdict
from statistics import mean

import numpy as np

from availability_check import score, METRICS
from availability_draws import PLAN_DRAWS, PATHS, HISTORY, DEST, MODELS, STREAM, N
from diagnostics import RESULTS, table, write_csv
from selection import sha, save, read
from stochastic_report import success

CRITERIA = (*METRICS, "replicated", "stable")
PAIRS = ("A0-A300", "A200-A300", "S-W", "T-R", "S-A300", "R-S", "T-S", "A300-A0")


def cohort():
    paths = {r["id"]: r for r in table(PATHS)}
    initial = {k for k, r in paths.items() if int(r["confirmed"])}
    earlier = {
        r["id"]
        for r in table(HISTORY)
        if r["period"] == "1-300" and int(r["intersection"])
    }
    reliable = {k for k in initial if int(paths[k]["intersection"])}
    absent = {k for k in initial if not int(paths[k]["archive"])}
    assert len(paths) == 400 and len(initial) == 138 and len(initial - earlier) == 120
    assert len(reliable) == 13 and len(absent) == 96 and absent.isdisjoint(reliable)
    return dict(
        initial=initial,
        stored=reliable,
        missing=initial - reliable,
        absent=absent,
        not_seen=initial - earlier,
        all=set(paths),
        other=set(paths) - initial,
    )


def outcomes():
    info = read(DEST / "checked.json")
    assert info["tests"] == sha(DEST / "tests.json")
    sizes = read(DEST / "tests.json")
    assert sizes["config"] == sha(PLAN_DRAWS)
    seen = {}
    n = 0
    for m in MODELS:
        folder = DEST / m
        assert info["models"][m] == sha(folder / "checked.json")
        proof = read(folder / "checked.json")
        assert all(sha(folder / f) == h for f, h in proof["files"].items())
        checks = [
            {r["program"]: r for r in table(folder / filename)}
            for filename in ("scores.csv", "scores-repeat.csv")
        ]
        assert checks[0].keys() == checks[1].keys() and set(seen).isdisjoint(checks[0])
        assert {h for h, a in checks[0].items() if a != checks[1][h]} == proof[
            "changes"
        ].keys()
        for h, a in checks[0].items():
            b = checks[1][h]
            k = a["id"]
            assert k == b["id"]
            first, second = [score(x, sizes["sizes"][k]) for x in (a, b)]
            first.update(
                replicated=first["intersection"] * second["intersection"],
                stable=first["expanded"] * second["expanded"],
            )
            seen[h] = k, a["pair"], first
        ident = table(folder / "selection.csv")
        assert len(ident) == 800 * N
        for j, r in enumerate(ident):
            assert (
                r["model"] == m
                and int(r["seed"]) == STREAM + j
                and int(r["slot"]) == j % N
            )
            h, k = r["program"], r["id"]
            v = int(r["show"])
            assert bool(h) != bool(int(r["invalid"]))
            if h:
                task, pair, labels = seen[h]
                assert task == k
            else:
                pair = "II"
                labels = dict.fromkeys(CRITERIA, 0)
            z = dict(model=m, id=k, show=v, slot=int(r["slot"]), program=h)
            z.update({f: int(r[f]) for f in ("tokens", "cutoff", "invalid")})
            z.update(
                labels,
                literal=int(r["literal_end"])
                * int(pair[v] == "P" and pair[1 - v] != "P"),
            )
            assert not z["literal"] or not z["joint"]
            n += 1
            yield z
    assert len(seen) == info["programs"] and n == info["count"] == 89600


def prompt_scores(rows):
    by = defaultdict(list)
    for r in rows:
        by[r["model"], r["id"], r["show"]].append(r)
    data = {}
    for (m, k, v), group in by.items():
        assert [x["slot"] for x in group] == list(range(N))
        a = next((x for x in group if x["joint"]), None)
        rec = dict(
            model=m,
            id=k,
            show=v,
            first=a["slot"] if a else "",
            program=a["program"] if a else "",
        )
        for f in ("tokens", "cutoff", "invalid", "literal", *CRITERIA):
            rec[f] = sum(x[f] for x in group)
        for f in CRITERIA:
            rec["first_" + f] = a[f] if a else 0
            rec["best_" + f] = int(bool(rec[f]))
        data[m, k, v] = rec
    return data


def task_scores(prompts, strata):
    out = {}
    for m in MODELS:
        for k in sorted(strata["all"]):
            g = [prompts[m, k, j] for j in (0, 1)]
            r = dict(model=m, id=k)
            r.update({name: int(k in ks) for name, ks in strata.items()})
            for f in ("tokens", "cutoff", "invalid", "literal"):
                r[f] = sum(v[f] for v in g)
            for f in CRITERIA:
                r[f] = sum(v[f] for v in g)
                r["any_" + f] = int(r[f] > 0)
                r["both_" + f] = int(all(v[f] for v in g))
                r["first_" + f] = int(any(v["first_" + f] for v in g))
                for q in (1, 4, 16):
                    r[f + "_at_" + str(q)] = mean(success(v[f], q) for v in g)
            out[m, k] = r
    return out


def summaries(data, strata):
    rows = []
    for name, subset in strata.items():
        for m in MODELS:
            scores = [data[m, k] for k in sorted(subset)]
            small = dict(group=name, model=m, n=len(scores), draws=2 * N * len(scores))
            for field in ("cutoff", "invalid", "literal", "tokens"):
                small[field] = sum(r[field] for r in scores)
            for field in CRITERIA:
                for pref in ("", "any_", "both_", "first_"):
                    small[pref + field] = sum(r[pref + field] for r in scores)
                for budget in (1, 4, 16):
                    f = field + "_at_" + str(budget)
                    small[f] = mean(r[f] for r in scores)
            rows.append(small)
    return rows


def effects(data, strata):
    out = []
    fields = [
        *("any_" + f for f in CRITERIA),
        "both_intersection",
        "first_intersection",
        "intersection_at_1",
        "intersection_at_4",
        "intersection_at_16",
    ]
    for group, ks in strata.items():
        n = len(ks)
        boot = (
            np.random.default_rng(42200)
            .multinomial(n, [1 / n] * n, 20000)
            .astype(float)
        )
        for label in PAIRS:
            a, b = label.split("-")
            x, y = (
                np.array([[data[m, k][f] for f in fields] for k in sorted(ks)])
                for m in (a, b)
            )
            d = x - y
            lo, hi = np.percentile(100 * (boot @ d) / n, [2.5, 97.5], axis=0)
            for j, f in enumerate(fields):
                out.append(
                    dict(
                        group=group,
                        contrast=label,
                        field=f,
                        n=n,
                        first=x[:, j].sum(),
                        second=y[:, j].sum(),
                        positive=int((d[:, j] > 0).sum()),
                        negative=int((d[:, j] < 0).sum()),
                        both=int(((x[:, j] > 0) & (y[:, j] > 0)).sum()),
                        pp=d[:, j].mean() * 100,
                        lo=lo[j],
                        hi=hi[j],
                    )
                )
    return out


def pattern_counts(data, strata):
    result = []
    models = ("A0", "A200", "A300", "S")
    for label, ks in strata.items():
        for f in ("intersection", "expanded", "public_small", "strict"):
            counts = Counter(tuple(data[m, k]["any_" + f] for m in models) for k in ks)
            for i in range(16):
                key = tuple(map(int, f"{i:04b}"))
                result.append(
                    dict(
                        group=label,
                        metric=f,
                        **dict(zip(models, key, strict=True)),
                        n=counts[key],
                    )
                )
    return result


def banks(prompts):
    out = {}
    actual = {
        (r["id"], int(r["show"])): r for r in table(RESULTS / "full-bank/audit.csv")
    }
    for k, v in {(k, v) for m, k, v in prompts}:
        stored = actual.get((k, v))
        for m in ("Logged", "A0", "A200", "A300"):
            if m == "Logged":
                rec = dict(
                    joint=int(bool(stored)),
                    passing=int(stored["intersection"]) if stored else 0,
                    best=int(stored["best_intersection"]) if stored else 0,
                )
            else:
                p = prompts[m, k, v]
                rec = dict(
                    joint=p["best_joint"],
                    passing=p["first_intersection"],
                    best=p["best_intersection"],
                )
            assert rec["passing"] <= rec["best"] <= rec["joint"]
            out[m, k, v] = dict(bank=m, id=k, show=v, old=int(bool(stored)), **rec)
    assert len(out) == 4 * 800 and len(actual) == 420
    return out


def on_requests(pool):
    rows = []
    for label, folder in (("A", "fixed-A"), ("S", "online-42-S")):
        events = table(RESULTS / folder / "events.csv")
        assert len(events) == (1498 if label == "A" else 905)
        for m in ("Logged", "A0", "A200", "A300"):
            ticks = defaultdict(list)
            for r in events:
                row = pool[m, r["id"], int(r["show"])]
                assert int(r["covered"]) == row["old"]
                ticks[int(r["step"])].append(row)
            for group in ("all", "absent", "present"):
                data = Counter(
                    n=0,
                    joint=0,
                    passing=0,
                    best=0,
                    selected=0.0,
                    selected_pass=0.0,
                    selected_best=0.0,
                )
                for step in sorted(ticks):
                    g = ticks[step]
                    count = sum(x["joint"] for x in g)
                    w = min(1, 2 / count) if count else 0.0
                    for x in g:
                        if group != "all" and (group == "present") != bool(x["old"]):
                            continue
                        data["n"] += 1
                        for f, s in (
                            ("joint", "selected"),
                            ("passing", "selected_pass"),
                            ("best", "selected_best"),
                        ):
                            data[f] += x[f]
                            data[s] += x[f] * w
                rows.append(dict(model=label, bank=m, group=group, **dict(data)))
    return rows


def main():
    strata = cohort()
    prompts = prompt_scores(outcomes())
    assert len(prompts) == 800 * len(MODELS)
    tasks = task_scores(prompts, strata)
    pool = banks(prompts)
    tables = dict(
        prompts=list(prompts.values()),
        tasks=list(tasks.values()),
        summary=summaries(tasks, strata),
        effects=effects(tasks, strata),
        patterns=pattern_counts(tasks, strata),
        banks=[pool[k] for k in sorted(pool)],
        requests=on_requests(pool),
    )
    for name, rows in tables.items():
        write_csv(DEST / (name + ".csv"), rows, freeze=True)
    save(
        DEST / "report.json",
        dict(
            checks=sha(DEST / "checked.json"),
            roster=sha(PATHS),
            earlier=sha(HISTORY),
            outputs={name: sha(DEST / (name + ".csv")) for name in tables},
        ),
        freeze=True,
    )
    for r in tables["summary"]:
        if r["group"] == "initial":
            print(r["model"], {f: r["any_" + f] for f in CRITERIA})
    for r in tables["requests"]:
        if r["group"] == "all":
            print(r)


if __name__ == "__main__":
    main()
