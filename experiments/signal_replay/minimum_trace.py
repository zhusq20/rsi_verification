"""Trace a numeric literal through min(inf, value) with a numeric sentinel.

This is the same intervention as the P0 numeric-summand check, adapted to
the operand of a minimum. Keep the original P0 audit and raw labels intact.
"""

import ast
import os
import tempfile

from batch_judge import private_runner
from behavior import key, usable_extra
from selection import read, save


def probe_minimum(check, q, j, lineno):
    c = q["programs"][j]
    x, y = q["pair"][j]
    z, w = q["pair"][1 - j]
    marker = "79300219"
    assert marker not in c
    tree = ast.parse(c)
    nodes = [
        n
        for n in ast.walk(tree)
        if isinstance(n, ast.Call)
        and isinstance(n.func, ast.Name)
        and n.func.id == "min"
        and n.lineno == lineno
    ]
    assert len(nodes) == 1
    node = nodes[0]
    assert len(node.args) == 2 and not node.keywords
    assert str(ast.literal_eval(node.args[1])).split() == y.split()
    name = ast.unparse(node.args[0])
    assert name == "min_uncute"
    assignments = sorted(
        (
            n
            for n in ast.walk(tree)
            if isinstance(n, ast.Assign) and ast.unparse(n.targets[0]) == name
        ),
        key=lambda n: n.lineno,
    )
    assert (
        len(assignments) == 2
        and ast.unparse(assignments[0].value) == "float('inf')"
        and assignments[1].value is node
    )
    assert (
        len(
            [
                n
                for n in ast.walk(tree)
                if isinstance(n, ast.Name)
                and n.id == name
                and isinstance(n.ctx, ast.Store)
            ]
        )
        == 2
    )
    node.args[1] = ast.Constant(int(marker))
    mutated = ast.unparse(tree)
    probes = [[check(c, (x, y)), check(c, (z, w))] for _ in range(2)]
    evidence = dict(
        direct=False,
        confirmed=False,
        operand_line=lineno,
        numeric_marker=int(marker),
        repeat=probes,
        same=check(c, (z, y)),
        marker=[check(mutated, (u, marker)) for u in (x, z)],
    )
    for i, (u, v) in enumerate(q["extra"]):
        if not usable_extra(q["body"], u) or v.split() == y.split():
            continue
        if check(c, (u, v)) == "wrong":
            evidence.update(
                extra=i,
                extra_same=check(c, (u, y)),
                extra_marker=check(mutated, (u, marker)),
            )
            break
    evidence["confirmed"] = (
        probes == [["pass", "wrong"]] * 2
        and evidence["same"]
        == evidence.get("extra_same")
        == evidence.get("extra_marker")
        == "pass"
        and evidence["marker"] == ["pass", "pass"]
    )
    return evidence


def complete_minima(decisions, folder, evidence):
    assert not os.environ["CUDA_VISIBLE_DEVICES"]
    pending = read(folder / "pending.json")
    for h, v in decisions.items():
        if h not in pending or "min_term" not in v:
            continue
        q = pending[h]
        assert key(q) == h
        with tempfile.TemporaryDirectory() as d:
            judge = private_runner(d)
            results = [
                probe_minimum(judge, q, j, ln) for j, ln in enumerate(v["min_term"])
            ]
        passed = len(results) == 2 and all(r["confirmed"] for r in results)
        evidence[h] = dict(
            state="confirmed" if passed else "unclear",
            source="numeric intervention on minimum",
            results=results,
        )
        del pending[h]
    save(folder / "pending.json", pending)
    save(folder / "evidence.json", evidence)
