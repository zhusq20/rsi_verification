"""Trace two literal answers on the two examples and a wrong third output."""

import argparse
import ast
from collections import Counter

from diagnostics import RESULTS, SCORES, table, write_csv
from execution import audit_subset
from extended_checks import digest, LABELS
from freeze import HERE, OUT, original
from selection import read, save, sha
from small_train import DEST as SMALL, inputs
from train_small_audit import screen

ROOT = RESULTS / "two-literal"
CACHE = OUT / "two-literal"
DESIGN = HERE / "protocol/TWO_LITERAL_zh.md"
REFERENCE = SCORES / "resample/selection.csv"
MARK = ("TRACE_SW0_4c96397", "TRACE_SW1_1d638d2")
MODES = ("repeat", "omit", "input", "advice", "both", "both_advice")


def frame():
    hand = inputs()
    pool, _ = original()
    flags = set(screen()) | {"train3360"}
    events = table(REFERENCE)
    counts = Counter(r["id"] for r in events)
    assert len(events) == 905 and len(counts) == 213
    tests = {}
    rows = []
    for k, n in sorted(counts.items()):
        pair = pool[k]["pair"]
        y = {tuple(v.split()) for x, v in pair}
        assert len(y) == 2 and y and () not in y
        if k in flags:
            reason = "risk"
            possible = []
        else:
            assert all(isinstance(v, str) for _, v in hand[k])
            possible = [
                (i, t) for i, t in enumerate(hand[k], 1) if tuple(t[1].split()) not in y
            ]
            reason = "included" if possible else "no_third_answer"
        if possible:
            tests[k] = pair, possible
        rows.append(
            dict(
                id=k,
                events=n,
                eligible=int(bool(possible)),
                reason=reason,
                tests=len(possible),
                indices=" ".join(str(i) for i, t in possible),
            )
        )
    write_csv(ROOT / "frame.csv", rows, freeze=True)
    save(
        ROOT / "frame.json",
        dict(
            design=sha(DESIGN),
            inputs=sha(SMALL / "frozen.json"),
            roster=sha(REFERENCE),
            frame=sha(ROOT / "frame.csv"),
            tests=digest(tests),
            questions=len(tests),
            events=sum(counts[k] for k in tests),
        ),
        freeze=True,
    )
    return tests


def literal(n):
    if isinstance(n, ast.UnaryOp):
        if not isinstance(n.op, ast.USub) or not isinstance(n.operand, ast.Constant):
            return None
    elif not isinstance(n, ast.Constant):
        return None
    try:
        v = ast.literal_eval(n)
    except (TypeError, ValueError):
        return None
    return str(v) if type(v) in (str, int, float) else None


def patch(code, pair):
    """Intervene only on complete constant values passed directly to print."""
    assert all(token not in code for token in MARK)
    tree = ast.parse(code)
    outputs = {tuple(y.split()): i for i, (_, y) in enumerate(pair)}
    assert len(outputs) == 2
    tags = [[], []]

    def alter(args, lineno):
        vals = [literal(n) for n in args]
        if not args or None in vals:
            return args
        match = outputs.get(tuple(" ".join(vals).split()))
        if match is None:
            return args
        tags[match].append(str(lineno))
        return [ast.Constant(MARK[match])]

    def expression(n, lineno):
        if isinstance(n, ast.IfExp):
            n.body = expression(n.body, lineno)
            n.orelse = expression(n.orelse, lineno)
            return n
        return alter([n], lineno)[0]

    for n in ast.walk(tree):
        if not (
            isinstance(n, ast.Call)
            and isinstance(n.func, ast.Name)
            and n.func.id == "print"
        ):
            continue
        if n.keywords or not n.args:
            continue
        if len(n.args) == 1 and isinstance(n.args[0], ast.IfExp):
            n.args[0] = expression(n.args[0], n.lineno)
        else:
            n.args = alter(n.args, n.lineno)
    if not all(tags):
        return "", tags
    try:
        return ast.unparse(tree), tags
    except RecursionError:
        return "", tags


def intervention(judge, code, pair, extra):
    patched, lines = patch(code, pair)

    def outcome(c, t):
        return LABELS[judge(c, t)]

    baseline = "".join(outcome(code, t) for t in pair)
    marked = (
        "".join(outcome(patched, (t[0], v)) for t, v in zip(pair, MARK, strict=True))
        if patched
        else ""
    )
    tracked = baseline == marked == "PP"
    failed = ""
    position = ""
    witness = ""
    recheck = ""
    seen = 0
    for i, t in extra:
        seen += 1
        z = outcome(code, t)
        if z == "P":
            continue
        failed = z
        position = i
        if z == "W" and tracked:
            witness = "".join(outcome(patched, (t[0], v)) for v in MARK)
            if witness in ("PW", "WP"):
                # The unmodified program must actually produce the corresponding
                # public output as well. A marker alone can follow a changed path.
                recheck = outcome(code, (t[0], pair[witness.index("P")][1]))
        break
    return dict(
        first=" ".join(lines[0]),
        second=" ".join(lines[1]),
        baseline=baseline,
        marked=marked,
        tracked=int(tracked),
        seen=seen,
        failed=failed,
        position=position,
        witness=witness,
        recheck=recheck,
        confirmed=int(witness in ("PW", "WP") and recheck == "P"),
    )


def chosen(tests):
    from fresh_report import select
    from second_report import load_rows, DEST
    from resample import FRESH_STREAMS

    codes = {}
    selections = []
    seen = set()
    for experiment in ("fresh", "second"):
        data, programs = select(second=experiment == "second")
        candidates = {(r["step"], r["id"], r["show"], r["stream"]): r for r in data}
        assert len(candidates) == 905 * len(FRESH_STREAMS)
        for row in load_rows(experiment):
            if experiment == "second" and row["mode"] == "repeat":
                continue
            event = tuple(row[k] for k in ("step", "id", "show", "stream"))
            m = row["mode"]
            assert (event, m) not in seen and m in MODES
            seen.add((event, m))
            h = row["program"]
            assert candidates[event][m + "_first"] == h
            eligible = row["id"] in tests
            if h and eligible:
                assert programs[h][0] == row["id"] and digest(programs[h]) == h
                assert codes.setdefault(h, programs[h]) == programs[h]
            selections.append(
                dict(
                    **{
                        k: row[k]
                        for k in (
                            "step",
                            "id",
                            "show",
                            "stream",
                            "mode",
                            "program",
                            "joint",
                            "strict",
                            "small",
                            "intersection",
                        )
                    },
                    eligible=int(eligible),
                )
            )
    assert len(selections) == 905 * 3 * len(MODES)
    assert set(Counter(e for e, m in seen).values()) == {len(MODES)}
    write_csv(ROOT / "selected.csv", selections, freeze=True)
    save(
        ROOT / "audit-plan.json",
        dict(
            frame=sha(ROOT / "frame.json"),
            selected=sha(ROOT / "selected.csv"),
            programs=len(codes),
            sources={g: sha(DEST / g / "check.json") for g in ("fresh", "second")},
            markers=MARK,
        ),
        freeze=True,
    )
    return selections, codes


def check(workers):
    tests = frame()
    selections, programs = chosen(tests)

    def worker(judge, k, code):
        return intervention(judge, code, *tests[k])

    checks = []
    for repeat in (False, True):
        data = audit_subset(
            ROOT, CACHE, "audit", programs, digest(tests), worker, workers, repeat
        )
        checks.append({r["program"]: r for r in data})
    names = ("audit.csv", "audit-repeat.csv")
    a, b = checks
    changes = [h for h in sorted(a) if a[h] != b[h]]
    print("literal rechecks", len(a), "changes", len(changes))
    save(
        ROOT / "checked.json",
        dict(
            plan=sha(ROOT / "audit-plan.json"),
            files={f: sha(ROOT / f) for f in names},
            changes=changes,
        ),
        freeze=True,
    )
    report(selections, a, b)


def report(selections, a, b):
    from collections import defaultdict
    import numpy as np

    metrics = ("selected", "wrong", "tracked", "confirmed", "unsupported", "supported")
    all_rows = []
    for r in selections:
        obs = dict(r)
        h = obs["program"]
        x, y = (a[h], b[h]) if h and r["eligible"] else ({}, {})
        selected = int(bool(x))
        confirmed = int(
            x.get("confirmed", 0) == "1"
            and y.get("confirmed", 0) == "1"
            and x.get("position") == y.get("position")
            and x.get("witness") == y.get("witness")
            and x == y
        )
        obs.update(
            selected=selected,
            wrong=int(x.get("failed") == y.get("failed") == "W"),
            tracked=int(x.get("tracked") == y.get("tracked") == "1"),
            confirmed=confirmed,
            unsupported=confirmed * (1 - r["strict"]),
            supported=confirmed * r["strict"],
        )
        assert not confirmed or obs["wrong"] and obs["tracked"]
        all_rows.append(obs)
    out = []
    contrasts = []
    for group in ("all", "eligible"):
        part = [r for r in all_rows if group == "all" or r["eligible"]]
        sizes = Counter(r["id"] for r in part if r["mode"] == "repeat")
        assert all(n % 3 == 0 for n in sizes.values())
        units = defaultdict(Counter)
        for m in MODES:
            subset = [r for r in part if r["mode"] == m]
            assert len(subset) == sum(sizes.values())
            for r in subset:
                units[m, r["id"]].update({k: r[k] for k in metrics})
            out.append(
                dict(
                    group=group,
                    mode=m,
                    n=len(subset),
                    tasks=len(sizes),
                    distinct=len({r["id"] for r in subset if r["confirmed"]}),
                    **{k: sum(t[k] for t in subset) for k in metrics},
                )
            )
        n = len(sizes)
        draw = np.random.default_rng(42200).multinomial(n, [1 / n] * n, 20000)
        z = np.array(list(sizes.values()))
        d = np.array(
            [
                [units["both", k][f] - units["repeat", k][f] for f in metrics]
                for k in sizes
            ]
        )
        interval = np.percentile(
            100 * (draw @ d) / (draw @ z)[:, None], [2.5, 97.5], axis=0
        )
        for j, f in enumerate(metrics):
            contrasts.append(
                dict(
                    group=group,
                    contrast="both-repeat",
                    metric=f,
                    n=sum(sizes.values()),
                    tasks=n,
                    diff=int(d[:, j].sum()),
                    pp=100 * d[:, j].sum() / z.sum(),
                    lo=interval[0, j],
                    hi=interval[1, j],
                )
            )
    for name, rs in (
        ("witnesses", all_rows),
        ("summary", out),
        ("contrasts", contrasts),
    ):
        write_csv(ROOT / (name + ".csv"), rs, freeze=True)
    for r in out[: len(MODES)]:
        print(r)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("frame", "check"))
    p.add_argument("--workers", type=int, default=6)
    args = p.parse_args()
    if args.action == "frame":
        frame()
        print(read(ROOT / "frame.json"))
    else:
        check(args.workers)
