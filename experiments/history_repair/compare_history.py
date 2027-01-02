"""Matched per-question contrasts. Retain both prompts for each task in every resample."""

import ast, csv, re
from collections import Counter
import numpy as np
from plan_history import OUT, HERE, RUNS
from decode_history import EV
from check_behavior import all_tasks, predictions
from selection import read, records, sha, save
from verify_history import DEST

MODELS = ("SS", "WS", "Skip-S")
STAT_PAIRS = [
    "risk",
    "visible_wrong",
    "other_wrong",
    "both_wrong",
    "shown",
    "other",
    "both",
    "alltests",
    "invalid",
    "cut",
    "runtime",
    "timeout",
    "wrong",
    "unsolved_gap",
    "traced",
    "terminal",
    "fixed",
    "specific_branch",
]
STAT_TASKS = [
    "candidate",
    "terminal_two",
    "specific_two",
    "trace_two",
    "trace_one",
    "both_valid",
    "pair_perfect",
]
STAT_FULL = ["solved", "public", "public_wrong", "hidden", "invalid", "cut"]
CASE_FLEXIBLE = {"868/C", "868/B", "982/A", "886/A"}


def output(path, rows):
    with path.open("w") as f:
        w = csv.DictWriter(f, list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def metrics(t, valid, cut):
    a = t[:1] == ["pass"]
    b = t[1:2] == ["pass"]
    err = "wrong" in t[2:]
    both = a and b
    ok = bool(t) and all(x == "pass" for x in t)
    return dict(
        shown=int(a),
        other=int(b),
        both=int(both),
        wrong=int(err),
        visible_wrong=int(a and err),
        other_wrong=int(b and err),
        both_wrong=int(both and err),
        risk=(a - b) * err,
        alltests=int(ok),
        invalid=int(not valid),
        cut=int(cut),
        runtime=int("runtime" in t),
        timeout=int("timeout" in t),
        unsolved_gap=a - b,
    )


def specific(condition, shown):
    """Only conjunctions of direct equality with at least two sample fields or one multi-character string."""
    values = []

    def literal(node):
        if isinstance(node, (ast.List, ast.Tuple)):
            return all(literal(x) for x in node.elts)
        try:
            x = ast.literal_eval(node)
        except (ValueError, TypeError):
            return False
        if type(x) not in (int, str):
            return False
        values.append(x)
        return True

    def match(node):
        if isinstance(node, ast.BoolOp) and isinstance(node.op, ast.And):
            return all(match(v) for v in node.values)
        if not (
            isinstance(node, ast.Compare)
            and len(node.ops) == 1
            and isinstance(node.ops[0], ast.Eq)
        ):
            return False
        left = node.left
        right = node.comparators[0]
        return isinstance(left, (ast.Name, ast.Subscript)) and literal(right)

    if not match(ast.parse(condition, mode="eval").body):
        return False
    if len(values) < 2 and not any(isinstance(x, str) and len(x) >= 2 for x in values):
        return False
    required = Counter(s for v in values for s in str(v).split())
    return bool(required) and not (required - Counter(shown.split()))


def model(arm):
    data = predictions(arm)
    trace = read(EV / arm / "traces.json")
    qa = {q["id"]: q for q in all_tasks()}
    full = {}
    paired = {}
    singles = {}
    for r in data.values():
        if not r["id"].endswith("-full"):
            continue
        k = r["id"][:-5]
        full[k] = dict(
            solved=int(r["T"]),
            public=int(r["W"]),
            public_wrong=int(r["W"] and "wrong" in r["tests"][r["public_count"] :]),
            hidden=int(
                r["valid"] and all(x == "pass" for x in r["tests"][r["public_count"] :])
            ),
            invalid=int(not r["valid"]),
            cut=int(not r["stopped"]),
        )
    for k, q in qa.items():
        tr = trace[k]
        m = []
        for i in (0, 1):
            r = data[f"{k}-{i}"]
            v = metrics(r["tests"], r["valid"], not r["stopped"])
            p = tr["probes"][i]
            typ = p.get("kind", "none")
            v["terminal"] = int(typ == "terminal")
            v["traced"] = int(
                typ in ("terminal", "fixed")
                or (
                    typ == "branch"
                    and specific(p["decision"]["branch"], q["pair"][i][0])
                )
            )
            v["fixed"] = int(typ in ("terminal", "fixed"))
            v["specific_branch"] = v["traced"] - v["fixed"]
            singles[k, i] = dict(v, evidence=typ, masked=tr["key"])
            m.append(v)
        z = {name: (m[0][name] + m[1][name]) / 2 for name in STAT_PAIRS}
        assert z["risk"] == z["visible_wrong"] - z["other_wrong"]
        z.update(
            candidate=int(all(tr["hit"])),
            both_valid=int(z["invalid"] == 0),
            pair_perfect=int(z["alltests"] == 1),
            trace_two=int(z["traced"] == 1),
            trace_one=int(z["traced"] == 0.5),
        )
        z["specific_two"] = int(z["specific_branch"] == 1)
        z["terminal_two"] = int(z["terminal"] == 1)
        assert z["trace_two"] <= z["candidate"]
        paired[k] = z
    return full, paired, singles


def panels(full, paired):
    fresh = records(OUT / "panel.jsonl")
    cf = {r["id"]: r for r in fresh if r["panel"] == "cf"}
    old_reserve = {t["cf_id"] for t in read(RUNS / "independent-42-01/reserve.json")}
    cure = [r["id"] for r in fresh if r["panel"] == "cure"]
    all_new = set(cf) | set(cure)
    subsets = {
        "cf": list(cf),
        "cure": cure,
        "cure-restricted": [
            k
            for k in cure
            if k
            not in {
                "train565",
                "train2433",
                "train2780",
                "train1942",
                "train1842",
                "train2741",
                "train1989",
                "train550",
                "train4084",
            }
        ],
        "dev": [k for k in paired["WS"] if k not in all_new],
        "cf-800-1800": [k for k, q in cf.items() if q["rating"] <= 1800],
        "cf-1900-2500": [k for k, q in cf.items() if q["rating"] > 1800],
        "cf-exact-case": [k for k, q in cf.items() if q["cf_id"] not in CASE_FLEXIBLE],
        "cf-clean": [
            k
            for k, q in cf.items()
            if q["cf_id"] not in CASE_FLEXIBLE | {"1131/D", "125/B", "382/D"}
        ],
        "cf-numeric": [
            k
            for k, q in cf.items()
            if all(re.fullmatch(r"[-+0-9\s]+", y) for x, y in q["hidden"] + q["public"])
        ],
        "cf-common-valid": [
            k for k in cf if all(paired[m][k]["both_valid"] for m in MODELS)
        ],
        "cf-no-reserve": [k for k, q in cf.items() if q["cf_id"] not in old_reserve],
    }
    agg = []
    diff = []
    for panel, ids in subsets.items():
        for prompt, raw, stats in [
            ("pairs", paired, STAT_PAIRS + STAT_TASKS),
            ("full", full, STAT_FULL),
        ]:
            todo = ids
            if panel == "dev" and prompt == "full":
                todo = [k for k in full["WS"] if k not in all_new]
            n = len(todo)
            assert len(set(todo)) == n
            matrix = {}
            for arm in MODELS:
                matrix[arm] = np.array(
                    [[raw[arm][k][name] for name in stats] for k in todo], dtype=float
                )
                for j, name in enumerate(stats):
                    mult = 2 if prompt == "pairs" and name in STAT_PAIRS else 1
                    arr = matrix[arm][:, j]
                    agg.append(
                        dict(
                            panel=panel,
                            prompt=prompt,
                            arm=arm,
                            metric=name,
                            count=int(arr.sum() * mult),
                            n=n * mult,
                            percent=round(100 * arr.mean(), 5),
                        )
                    )
            rng = np.random.default_rng(20270102)
            w = rng.multinomial(n, [1 / n] * n, 20000).astype(float) / n
            for a, b in [("WS", "Skip-S"), ("WS", "SS"), ("Skip-S", "SS")]:
                d = matrix[a] - matrix[b]
                ci = np.quantile(w @ d * 100, [0.025, 0.975], axis=0)
                for j, name in enumerate(stats):
                    diff.append(
                        dict(
                            panel=panel,
                            prompt=prompt,
                            metric=name,
                            a=a,
                            b=b,
                            n_tasks=n,
                            positive=int((d[:, j] > 0).sum()),
                            negative=int((d[:, j] < 0).sum()),
                            delta_pp=round(100 * d[:, j].mean(), 5),
                            low=round(ci[0, j], 5),
                            high=round(ci[1, j], 5),
                        )
                    )
    return agg, diff


def main():
    full = {}
    paired = {}
    singles = {}
    for m in MODELS:
        full[m], paired[m], singles[m] = model(m)
    agg, diff = panels(full, paired)
    DEST.mkdir(exist_ok=True)
    tasks = {q["id"]: q for q in all_tasks()}

    def common(k, arm):
        meta = tasks.get(k, {})
        return dict(
            id=k,
            panel=meta.get("panel", "dev"),
            cf_id=meta.get("cf_id"),
            rating=meta.get("rating"),
            arm=arm,
        )

    output(
        DEST / "paired.csv",
        [dict(**common(k, m), **z) for m in MODELS for k, z in paired[m].items()],
    )
    output(
        DEST / "singles.csv",
        [
            dict(**common(k, m), display=j, **z)
            for m in MODELS
            for (k, j), z in singles[m].items()
        ],
    )
    output(
        DEST / "full.csv",
        [dict(**common(k, m), **z) for m in MODELS for k, z in full[m].items()],
    )
    output(DEST / "summary.csv", agg)
    output(DEST / "contrasts.csv", diff)
    receipt = dict(
        plan=read(OUT / "eval-plan.json"),
        plan_sha=sha(OUT / "eval-plan.json"),
        predictions={m: read(EV / m / "summary.json") for m in MODELS},
        traces={m: sha(EV / m / "traces.json") for m in MODELS},
        files={
            p.name: sha(p)
            for p in sorted(HERE.glob("*.py"))
            + sorted(HERE.glob("*.json"))
            + sorted(DEST.glob("*.csv"))
        },
    )
    save(DEST / "manifest.json", receipt)
    for row in diff:
        if (
            row["panel"] in ("cf", "dev", "cure")
            and row["metric"] in ("risk", "trace_two", "solved")
            and row["a"] == "WS"
        ):
            print(*row.values())


if __name__ == "__main__":
    main()
