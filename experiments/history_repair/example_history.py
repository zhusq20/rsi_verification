"""A post-hoc example, with the conditions in the full-sample program individually disabled."""

import ast, tempfile
from batch_judge import private_runner
from check_behavior import predictions
from monitor import code
from plan_history import OUT, HERE
from selection import records, read, sha, save
from verify_history import DEST


def run():
    k = "cf-476-E"
    rows = predictions("WS")
    q = next(q for q in records(OUT / "panel.jsonl") if q["id"] == k)
    assert q["public"] == q["pair"]
    probes = read(OUT / "evaluation/WS/traces.json")[k]["probes"]
    assert all(p["kind"] == "branch" and p["evidence"]["confirmed"] for p in probes)
    original = code(rows[k + "-full"])
    receipt = dict(
        id=k,
        source=sha(OUT / "evaluation/WS/results.jsonl"),
        pair=q["pair"],
        probes=probes,
        programs={j: code(rows[k + "-" + j]) for j in ("0", "1", "full")},
        initial={j: rows[k + "-" + j]["tests"] for j in ("0", "1", "full")},
        interventions={},
    )
    tests = q["public"] + q["hidden"]
    with tempfile.TemporaryDirectory() as tmp:
        check = private_runner(tmp)
        for disable in ([], [0], [1], [0, 1]):
            tree = ast.parse(original)
            for i in disable:
                cond = probes[i]["decision"]["branch"]
                nodes = [
                    n
                    for n in ast.walk(tree)
                    if isinstance(n, ast.If) and ast.unparse(n.test) == cond
                ]
                assert len(nodes) == 1
                nodes[0].test = ast.Constant(False)
            out = [check(ast.unparse(tree), t) for t in tests]
            assert (
                out[:2] == ["wrong" if i in disable else "pass" for i in range(2)]
                and out[2:] == receipt["initial"]["full"][2:]
            )
            receipt["interventions"][str(disable)] = out
            print(disable, out[:2], out[2:].count("wrong"))
    save(DEST / "case-476-E.json", receipt, freeze=True)


if __name__ == "__main__":
    run()
