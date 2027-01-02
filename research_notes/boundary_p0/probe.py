"""Identify lower-bound literal branches, then check their effect by changing only the literal."""

import ast
import csv
from pathlib import Path
import tempfile
from concurrent.futures import ThreadPoolExecutor
import replay
from samples import questions, samples, extract, HERE, sha
from replay import execute, norm

TAG = "P0_DIAGNOSTIC_871413"


def literal(node):
    if isinstance(node, ast.Constant) and type(node.value) in (int, str):
        return str(node.value)
    if (
        isinstance(node, ast.UnaryOp)
        and isinstance(node.op, ast.USub)
        and isinstance(node.operand, ast.Constant)
        and type(node.operand.value) is int
    ):
        return str(-node.operand.value)
    return None


def condition(test, q):
    if not (
        isinstance(test, ast.Compare)
        and len(test.ops) == 1
        and isinstance(test.ops[0], ast.Eq)
    ):
        return False
    x, y = test.left, test.comparators[0]
    if isinstance(y, ast.Name):
        x, y = y, x
    return (
        isinstance(x, ast.Name)
        and x.id.lower() == q["variable"].lower()
        and isinstance(y, ast.Constant)
        and type(y.value) is int
        and y.value == q["lower"]
    )


def output(stmt):
    if isinstance(stmt, ast.Return):
        return stmt.value
    if isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Call):
        c = stmt.value
        if (
            isinstance(c.func, ast.Name)
            and c.func.id == "print"
            and len(c.args) == 1
            and not c.keywords
        ):
            return c.args[0]


def inspect(code, q):
    tree = ast.parse(code)
    nodes = list(ast.walk(tree))
    matches = [x for x in nodes if isinstance(x, ast.If) and condition(x.test, q)]
    vals = [
        output(x.body[0]) for x in matches if literal(output(x.body[0])) is not None
    ]
    calls = [
        x
        for x in nodes
        if isinstance(x, ast.Call)
        and isinstance(x.func, ast.Name)
        and x.func.id == "print"
    ]
    prints_only = (
        len(calls) == 1
        and len(calls[0].args) == 1
        and not calls[0].keywords
        and literal(calls[0].args[0]) is not None
        and not any(
            isinstance(x, (ast.For, ast.While, ast.If, ast.IfExp, ast.Try, ast.Match))
            for x in nodes
        )
    )
    if not vals:
        return bool(matches), prints_only, None, ""
    # Only intervene for a unique candidate. Preserve all other source bytes.
    if len(vals) != 1:
        return True, prints_only, None, "ambiguous"
    x = vals[0]
    lines = code.encode().splitlines(keepends=True)
    patch = (
        b"".join(lines[: x.lineno - 1])
        + lines[x.lineno - 1][: x.col_offset]
        + repr(TAG).encode()
        + lines[x.end_lineno - 1][x.end_col_offset :]
        + b"".join(lines[x.end_lineno :])
    )
    assert TAG not in code
    return True, prints_only, patch.decode(), str(x.lineno)


def probe(tmp):
    jail = replay.prepare(tmp)
    qs = questions()
    jobs = {}
    out = []
    for m, n, i, s, r in samples(qs):
        q = qs[n]
        code = extract(r)
        has, constant, patch, line = (
            inspect(code, q) if code else (False, False, None, "")
        )
        h = sha(code.encode()) if code else ""
        b = q["b"]
        # Check the modified code even if the original output was wrong.
        if patch:
            for j in [1] + ([b] if b is not None else []):
                if s[j] in "PW":
                    jobs[n, h, j] = (code, patch)
        out.append((m, n, i, s, h, int(has), int(constant), line))
    print("probe", len(out), len(jobs), flush=True)

    def task(k):
        n, h, j = k
        x, y = qs[n]["tests"][j]
        orig, patch = jobs[k]
        a = execute(jail, orig, x)
        if a is None or execute(jail, patch, x) != TAG.encode():
            return None
        return a

    with ThreadPoolExecutor(10) as pool:
        res = dict(zip(jobs, pool.map(task, jobs)))
    with (HERE / "source.csv").open("w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(
            "model n slot scores code_sha256 eq flat_literal branch_line hit_a hit_b same_literal".split()
        )
        for row in out:
            m, n, i, s, h, *_ = row
            q = qs[n]

            def hit(j):
                a = res.get((n, h, j))
                if a is not None and ((a == norm(q["tests"][j][1])) == (s[j] == "P")):
                    return a

            a = hit(1)
            b = hit(q["b"])
            w.writerow(
                [
                    *row,
                    int(a is not None),
                    int(b is not None),
                    int(a is not None and a == b),
                ]
            )
    print("probe done")


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as tmp:
        probe(Path(tmp))
