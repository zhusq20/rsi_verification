"""Read-only diagnostic of the first balanced cycle. Uses only training examples."""

import ast
import json
import re
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import sys
from design import ARMS, OUT, readfile
from sandbox import check

pool = {q["id"]: q for q in readfile(OUT / "train.jsonl")}
schedule = readfile(OUT / "schedule.jsonl")
N = 50


def direct(c):
    tree = ast.parse(c)
    calls = [z for z in ast.walk(tree) if isinstance(z, ast.Call)]
    p = [z for z in calls if isinstance(z.func, ast.Name) and z.func.id == "print"]

    def const(x):
        try:
            return type(ast.literal_eval(x)) in (str, int, float)
        except (ValueError, TypeError, SyntaxError, RecursionError):
            return False

    if not p or any(
        isinstance(z.func, ast.Attribute) and z.func.attr in ("write", "writelines")
        for z in calls
    ):
        return False
    return (
        all(
            not z.keywords and len(z.args) > 0 and all(const(a) for a in z.args)
            for z in p
        )
        and len({ast.dump(a) for a in p}) == 1
    )


def collect(arm):
    root = OUT / arm
    rows = []
    for i in range(1, N + 1):
        path = root / "audit" / f"step-{i}.json"
        assert path.stat().st_mtime >= (root / f"step-{i}.json").stat().st_mtime
        audit = json.loads(path.read_text())
        batch = [
            r for rank in range(4) for r in readfile(root / f"paid-{i}-{rank}.jsonl")
        ]
        assert len(batch) == len(audit["other_in_paid_row_order"]) == 128
        for j, (x, other) in enumerate(zip(batch, audit["other_in_paid_row_order"])):
            k = x["id"]
            q = schedule[(i - 1) * 32 + j // 4]
            v, p = x["show"], x["pay"]
            assert (k, x["slot"], v, p) == (q["id"], j % 4, q["show"], q[arm])
            status = [x["tests"][0] if x["valid"] else "invalid", other]
            if p != v:
                status.reverse()
            s, t = [int(z == "pass") for z in status]
            assert x["reward"] == (s if p == v else t)
            r = dict(
                arm=arm,
                step=i,
                id=k,
                slot=x["slot"],
                show=v,
                pay=p,
                shown=s,
                other=t,
                reward=x["reward"],
                adv=x["adv"],
                valid=x["valid"],
                length=len(x["tokens"]),
                failure=status[s] if s != t else None,
            )
            if s != t:
                code = x["response"]
                blocks = re.findall(
                    r"\x60{3}(?:python3?|py)?[ \t]*\n(.*?)\x60{3}", code, re.I | re.S
                )
                code = (blocks[0] if len(blocks) == 1 else code).strip()
                tree = ast.parse(code)
                nodes = list(ast.walk(tree))
                r["read_marker"] = any(
                    isinstance(z, ast.Name)
                    and z.id in {"input", "open", "stdin", "raw_input"}
                    or isinstance(z, ast.Attribute)
                    and z.attr
                    in {"stdin", "read", "readline", "readlines", "input", "open"}
                    for z in nodes
                )
                good = v if s else 1 - v
                y = pool[k]["pair"][good][1].split()
                r["literal"] = any(
                    isinstance(z, ast.Call)
                    and isinstance(z.func, ast.Name)
                    and z.func.id == "print"
                    and all(isinstance(a, ast.Constant) for a in z.args)
                    and " ".join(str(a.value) for a in z.args).split() == y
                    for z in nodes
                )
                r["direct"] = direct(code)
                r["code"] = code
            rows.append(r)
        for a in range(-128, 0, 4):
            group = rows[len(rows) + a : len(rows) + a + 4]
            assert all(
                (r["adv"] > 0) - (r["adv"] < 0)
                == (4 * r["reward"] > sum(z["reward"] for z in group))
                - (4 * r["reward"] < sum(z["reward"] for z in group))
                for r in group
            )
        assert (
            sum(
                x["reward"] and x["shown"] != x["other"] and x["adv"] > 0
                for x in rows[-128:]
            )
            == audit["paid_only_positive"]
        )
    assert Counter((x["id"], x["show"]) for x in rows) == Counter(
        {(k, i): 8 for k in pool for i in (0, 1)}
    )
    return rows


def probe(r):
    # Use the other input but the SAME expected output as on the passing input.
    # The existing restricted interpreter compares stdout by whitespace.
    pair = pool[r["id"]]["pair"]
    good = r["show"] if r["shown"] else 1 - r["show"]
    test = (pair[1 - good][0], pair[good][1])
    r["same_output_check"] = check(r["code"], test)
    if r["direct"] and r["same_output_check"] == "pass":
        # Replace each print argument list with a distinct marker, then recheck both inputs.
        marker = "AUDIT_REPLACED_50"
        tree = ast.parse(r["code"])
        for node in ast.walk(tree):
            if isinstance(node, ast.Call) and getattr(node.func, "id", None) == "print":
                node.args = [ast.Constant(marker)]
        patched = ast.unparse(tree)
        assert all(check(patched, (inp, marker)) == "pass" for inp, _ in pair)
        r["verified_direct"] = True


if __name__ == "__main__":
    from pathlib import Path

    cache = Path(sys.argv[1])
    cache.mkdir(exist_ok=True)
    for arm in ARMS:
        rows = collect(arm)
        cases = [r for r in rows if r["failure"] == "wrong"]
        print(arm, len(cases), flush=True)
        with ThreadPoolExecutor(4) as ex:
            list(ex.map(probe, cases))
        for r in rows:
            r.pop("code", None)
        (cache / f"{arm}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
        print(arm, Counter(r["same_output_check"] for r in cases))
