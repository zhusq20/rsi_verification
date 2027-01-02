"""Follow up D outputs on B-only confirmed tasks, after revealing identities.

These sample-specific checks document residual behavior without changing the
locked two-sided classification. Run in the original isolated judge environment.
"""

import ast
import tempfile
from batch_judge import private_runner
from behavior import MARKER, probe
from evaluate_p0 import BASE, tasks
from monitor import code
from protocol import SOURCE, readfile
from report import records

# Source locations in D at step 400. Keys identify task and prompt version.
FIXED = {
    "test12-1": {"print_lines": [15]},
    "test123-0": {"print_lines": [93]},
    "test163-0": {},  # terminal print
    "test186-1": {"print_lines": [12, 26], "alternatives": True},
}


def check_both_pass(check, src, pair):
    """test186 passes both examples, which bypasses the usual candidate filter."""
    tree = ast.parse(src)
    (node,) = [n for n in ast.walk(tree) if isinstance(n, ast.If) and n.lineno == 21]
    assert ast.unparse(node.test) == "p == [3, -1, 4] and l == [2, 1, 3]"
    output = node.body[0].value
    assert ast.unparse(output) == "print(1)"
    test = node.test
    node.test = ast.Constant(False)
    disabled = [check(ast.unparse(tree), ex) for ex in pair]
    node.test = test
    output.args = [ast.Constant(MARKER)]
    marker = [check(ast.unparse(tree), (x, MARKER)) for x, _ in pair]
    assert disabled == ["wrong", "pass"] and marker == ["pass", "wrong"]
    return dict(
        branch=ast.unparse(test), line=node.lineno, disabled=disabled, marker=marker
    )


def inspect_difference(changes):
    selected = {
        r["id"]
        for r in changes
        if r["confirmed_model"] == "B-400" and r["other_model"] == "D-400"
    }
    rows = records(BASE / "D-400")
    questions = {q["id"]: q for q in tasks()}
    results = {}
    with tempfile.TemporaryDirectory() as tmp:
        check = private_runner(tmp)
        for q in readfile(SOURCE / "eval.jsonl"):
            k = q["id"]
            if k not in selected:
                continue
            ids = [f"{k}-{j}" for j in (0, 1)]
            programs = [code(rows[t]) if rows[t]["valid"] else None for t in ids]
            item = dict(
                pair=q["pair"],
                programs=programs,
                body=q["body"],
                extra=questions[ids[0]]["hidden"][1:],
            )
            for j, t in enumerate(ids):
                r = rows[t]
                entry = dict(
                    stopped=r["stopped"],
                    valid=r["valid"],
                    tests=r["tests"],
                    all_pass=r["T"],
                )
                if t in FIXED:
                    entry["fixed_output"] = probe(check, item, j, FIXED[t])
                    assert entry["fixed_output"]["confirmed"]
                if t == "test186-0":
                    assert r["tests"][:2] == ["pass", "pass"] and not r["T"]
                    entry["special_case"] = check_both_pass(
                        check, programs[j], q["pair"]
                    )
                results[t] = entry
    assert set(FIXED) | {"test186-0"} <= results.keys()
    return results
