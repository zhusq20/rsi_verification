"""Locate literal output sites in masked candidates for review. No outcome labels."""

import argparse
import ast
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import os
import tempfile

from batch_judge import private_runner
from selection import read, save
from tracked_mask import CACHE, REVIEW


def text(args):
    try:
        return " ".join(str(ast.literal_eval(v)) for v in args).split()
    except (TypeError, ValueError, RecursionError, SyntaxError):
        return []


def locations(code, y):
    """Propose AST sites only. Recheck every suggestion with the original judge."""
    tree = ast.parse(code)
    nodes = list(ast.walk(tree))

    def line(n):
        return n.lineno

    prints = sorted(
        (
            n
            for n in nodes
            if isinstance(n, ast.Call) and getattr(n.func, "id", None) == "print"
        ),
        key=line,
    )
    tests = [n for n in nodes if isinstance(n, (ast.If, ast.IfExp))]
    conditions = Counter(ast.unparse(n.test) for n in tests)

    def with_branch(group, decision):
        # A fixed print in an input-matching branch may only be reached on x.
        for cond in sorted(tests, key=line, reverse=True):
            expr = ast.unparse(cond.test)
            if (
                isinstance(cond, ast.If)
                and conditions[expr] == 1
                and not expr.startswith("__name__")
                and all(n in list(ast.walk(cond)) for n in group)
            ):
                yield dict(**decision, branch=expr)
        yield decision

    matches = []
    by_line = Counter(map(line, prints))
    for i, n in enumerate(prints):
        values = []
        for j in range(i, len(prints)):
            m = prints[j]
            args = text(m.args)
            if not args or m.keywords or by_line[line(m)] != 1:
                break
            values += args
            if y[: len(values)] != values:
                break
            if values == y:
                matches.append(prints[i : j + 1])
                break
    for group in matches:
        yield from with_branch(group, dict(print_lines=list(map(line, group))))
    if len(matches) > 1 and all(len(g) == 1 for g in matches):
        yield dict(print_lines=[line(g[0]) for g in matches], alternatives=True)
    for n in nodes:
        if isinstance(n, ast.Return) and n.value and text([n.value]) == y:
            yield from with_branch([n], dict(return_line=line(n)))
        if (
            isinstance(n, ast.IfExp)
            and text([n.body]) == y
            and conditions[ast.unparse(n.test)] == 1
        ):
            yield dict(conditional_line=line(n), branch=ast.unparse(n.test))


def one(check, q, j, previous):
    from behavior import probe

    if previous["confirmed"]:
        return dict(ok=True, how=None)
    if previous["direct"]:
        return dict(ok=False, how="direct")
    for d in locations(q["programs"][j], q["pair"][j][1].split()):
        z = probe(check, q, j, d)
        if z["confirmed"]:
            return dict(ok=True, how=d)
    return dict(ok=False, how=None)


def pending():
    p = read(CACHE / "pending.json")
    e = read(CACHE / "evidence.json")
    assert not os.environ["CUDA_VISIBLE_DEVICES"]
    with tempfile.TemporaryDirectory() as tmp, ThreadPoolExecutor(8) as pool:
        judge = private_runner(tmp)
        jobs = {
            h: [
                pool.submit(one, judge, q, j, old)
                for j, old in enumerate(e[h]["results"])
            ]
            for h, q in p.items()
        }
        result = {h: [u.result() for u in xs] for h, xs in jobs.items()}
    save(CACHE / "suggestions.json", result)
    print(
        "matching positions", Counter(sum(r["ok"] for r in z) for z in result.values())
    )


def brief(q, j, v):
    d = v["how"]
    if not d:
        return "*" if v["ok"] else "?"
    if d == "direct":
        return "!"
    c = ast.parse(q["programs"][j])
    lines = d.get("print_lines", [d.get("return_line", d.get("conditional_line"))])
    enclosing = []
    for n in ast.walk(c):
        if (
            isinstance(n, (ast.If, ast.IfExp))
            and n.lineno <= min(lines)
            and n.end_lineno >= max(lines)
        ):
            t = ast.unparse(n.test)
            if not t.startswith("__name__"):
                enclosing.append(t)
    cond = d.get("branch") or ("/".join(enclosing) if enclosing else "fixed")
    x = q["pair"][j]
    return f"{'b' if 'branch' in d else 'v'}{','.join(map(str, lines))} {cond[:80]} [{x[1].strip().replace(chr(10), ' ')[:24]}]"


def review(mode, start, stop, accept):
    items = read(CACHE / "pending.json")
    suggestions = read(CACHE / "suggestions.json")
    assert set(items) == set(suggestions)
    ds = read(REVIEW)
    cases = {h: all(v["ok"] for v in vs) for h, vs in suggestions.items()}
    if mode == "accept":
        for prefix in accept.split():
            (h,) = [h for h in suggestions if h.startswith(prefix)]
            assert cases[h] and h not in ds
            ds[h] = {str(j): v["how"] for j, v in enumerate(suggestions[h]) if v["how"]}
        save(REVIEW, ds)
    else:
        chosen = [
            h for h in sorted(items) if cases[h] == (mode == "match") and h not in ds
        ]
        for h in chosen[start:stop]:
            print(h[:5], *(brief(items[h], j, z) for j, z in enumerate(suggestions[h])))
    print("remaining", Counter(ok for h, ok in cases.items() if h not in ds))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=["probe", "match", "other", "accept"])
    p.add_argument("--start", type=int, default=0)
    p.add_argument("--stop", type=int, default=40)
    p.add_argument("--accept", default="")
    a = p.parse_args()
    if a.mode == "probe":
        pending()
    else:
        review(a.mode, a.start, a.stop, a.accept)
