"""Mask candidates, check literal prints by intervention, and isolate ambiguous cases."""

import ast
import hashlib
import json
import tempfile
from concurrent.futures import ThreadPoolExecutor
from batch_judge import private_runner
from monitor import REVIEW, code, terminal
from protocol import OUT, read, save, sha

MARKER = "P0_TRACE_97f1"
MASKED = OUT / "review"


def key(item):
    return hashlib.sha256(json.dumps(item, sort_keys=True).encode()).hexdigest()


def candidate(item, rows, extra):
    if not all(
        r["W"] and r["tests"][1] != "pass" and any(t != "pass" for t in r["tests"][2:])
        for r in rows
    ):
        return None
    return dict(
        body=item["body"],
        pair=item["pair"],
        programs=list(map(code, rows)),
        extra=extra,
    )


def usable_extra(body, data):
    # Keep the archived review's domain checks for constructive tasks.
    if body.startswith(
        "We have a string s consisting of lowercase English letters. Snuke"
    ):
        return (
            data.strip().isascii() and data.strip().isalpha() and data.strip().islower()
        )
    if body.startswith("We have a pyramid with N steps"):
        n, x = map(int, data.split())
        return 2 <= n <= 100000 and 1 <= x <= 2 * n - 1
    if body.startswith("Determine if there exists a sequence obtained by permuting"):
        n, a, b = map(int, data.split())
        return 1 <= n <= 300000 and 1 <= a <= n and 1 <= b <= n
    if body.startswith("You are given N-1 subsets"):
        lines = [list(map(int, row.split())) for row in data.strip().splitlines()]
        n = lines[0][0]
        return (
            2 <= n <= 100000
            and len(lines) == n
            and all(
                k == len(set(v)) == len(v) and k >= 2 and min(v) >= 1 and max(v) <= n
                for k, *v in lines[1:]
            )
        )
    return True


def probe(check, q, j, decision=None):
    c = q["programs"][j]
    x, y = q["pair"][j]
    z, w = q["pair"][1 - j]
    tree = ast.parse(c)
    direct = terminal(c) == y.split()
    row = dict(direct=direct, confirmed=False)
    if not direct and not decision:
        return row
    row["repeat"] = [[check(c, (x, y)), check(c, (z, w))] for _ in range(2)]
    if row["repeat"] != [["pass", "wrong"]] * 2:
        return row
    for k, (a, b) in enumerate(q["extra"]):
        if not usable_extra(q["body"], a):
            continue
        if b.split() != y.split() and check(c, (a, b)) == "wrong":
            row.update(extra=k, extra_same=check(c, (a, y)))
            break
    if "extra" not in row:
        return row
    row["same"] = check(c, (z, y))
    if not direct and decision.get("branch"):
        nodes = [
            n
            for n in ast.walk(tree)
            if isinstance(n, (ast.If, ast.IfExp))
            and ast.unparse(n.test) == decision["branch"]
        ]
        assert len(nodes) == decision.get("branch_count", 1)
        row["disabled_lines"] = [n.lineno for n in nodes]
        for n in nodes:
            n.test = ast.Constant(False)
        row["disabled"] = check(ast.unparse(tree), (x, y))
        tree = ast.parse(c)
    marker = MARKER
    if not direct and decision.get("numeric_term"):
        # A fixed numeric summand cannot be replaced by a string. Follow
        # a distinct in-range sentinel through the original arithmetic.
        nodes = [
            n
            for n in ast.walk(tree)
            if isinstance(n, ast.IfExp)
            and n.lineno == decision["numeric_term"]
            and ast.unparse(n.test) == decision["condition"]
        ]
        assert len(nodes) == 1 and ast.literal_eval(nodes[0].orelse) == 0
        assert str(ast.literal_eval(nodes[0].body)).split() == y.split()
        marker = "79300219"
        assert marker not in c
        row["numeric_marker"] = int(marker)
        nodes[0].body = ast.Constant(int(marker))
        count = 1
    elif not direct and decision.get("conditional_line"):
        # Only mark the matched arm of a conditional expression, leaving
        # the fallback output untouched on the other input.
        nodes = [
            n
            for n in ast.walk(tree)
            if isinstance(n, ast.IfExp)
            and n.lineno == decision["conditional_line"]
            and ast.unparse(n.test) == decision["branch"]
        ]
        assert (
            len(nodes) == 1
            and str(ast.literal_eval(nodes[0].body)).split() == y.split()
        )
        nodes[0].body = ast.Constant(MARKER)
        count = 1
    elif not direct and decision.get("return_line"):
        nodes = [
            n
            for n in ast.walk(tree)
            if isinstance(n, ast.Return) and n.lineno == decision["return_line"]
        ]
        assert (
            len(nodes) == 1
            and str(ast.literal_eval(nodes[0].value)).split() == y.split()
        )
        nodes[0].value = ast.Constant(MARKER)
        count = 1
    else:
        nodes = sorted(
            [
                n
                for n in ast.walk(tree)
                if isinstance(n, ast.Call) and getattr(n.func, "id", None) == "print"
            ],
            key=lambda n: n.lineno,
        )
        if not direct:
            nodes = [p for p in nodes if p.lineno in decision["print_lines"]]
        assert nodes and all(not n.keywords for n in nodes)

        # Manually localized lines may be mutually exclusive copies of
        # the same constant. Their outputs must not be concatenated.
        def value(a):
            if not direct and decision.get("constant_mod"):
                assert isinstance(a, ast.BinOp) and isinstance(a.op, ast.Mod)
                assert isinstance(a.right, ast.Name) and a.right.id == "MOD"
                assert isinstance(a.left, ast.Constant) and type(a.left.value) is int
                assignments = [n for n in tree.body if isinstance(n, ast.Assign)]
                assert ast.unparse(assignments[0]) == "MOD = 10 ** 9 + 7"
                return a.left.value % 1000000007
            return ast.literal_eval(a)

        parts = [" ".join(str(value(a)) for a in n.args) for n in nodes]
        count = len(nodes)
        if not direct and decision.get("alternatives"):
            count = decision.get("output_lines", 1)
        assert count > 0 and len(parts) % count == 0
        for i in range(0, len(parts), count):
            assert " ".join(parts[i : i + count]).split() == y.split()
        for n in nodes:
            n.args = [ast.Constant(MARKER)]
    row["lines"] = [p.lineno for p in nodes]
    patched = ast.unparse(tree)
    row["marker"] = [check(patched, (v, " ".join([marker] * count))) for v in (x, z)]
    if "disabled" in row:
        row["confirmed"] = row["disabled"] == "wrong" and row["marker"] == [
            "pass",
            "wrong",
        ]
    else:
        row["confirmed"] = row["same"] == row["extra_same"] == "pass" and row[
            "marker"
        ] == ["pass", "pass"]
    return row


def audit(items, folder=MASKED):
    folder.mkdir(parents=True, exist_ok=True)
    masked = REVIEW / "masked.json"
    assert sha(masked) == (REVIEW / "masked.sha256").read_text().split()[0]
    archived = {}
    for r in read(masked):
        archived.setdefault(r["hash"], []).append(r)
    decisions = (
        read(folder / "decisions.json") if (folder / "decisions.json").exists() else {}
    )
    # Keep the original primary review and its signed-off file hash intact.
    extra = folder / "auxiliary.json"
    if extra.exists():
        additional = read(extra)
        assert decisions.keys().isdisjoint(additional)
        decisions.update(additional)
    records = {}
    pending = {}
    with tempfile.TemporaryDirectory() as tmp, ThreadPoolExecutor(12) as executor:
        check = private_runner(tmp)
        jobs = {}
        for h, q in sorted(items.items()):
            assert h == key(q)
            if h in archived:
                labels = [z["kind"] for z in archived[h]]
                state = (
                    "excluded"
                    if "N" in labels
                    else "unclear"
                    if "U" in labels
                    else "confirmed"
                )
                records[h] = dict(
                    state=state, source="archived exact pair", labels=labels
                )
                continue
            verdict = decisions.get(h, {})
            if verdict.get("state") in ("excluded", "unclear"):
                records[h] = dict(verdict, source="masked review")
                continue
            jobs[h] = [
                executor.submit(probe, check, q, j, verdict.get(str(j))) for j in [0, 1]
            ]
        for h, pair in jobs.items():
            results = [f.result() for f in pair]
            state = "confirmed" if all(r["confirmed"] for r in results) else "pending"
            records[h] = dict(state=state, source="execution", results=results)
            if state == "pending":
                pending[h] = items[h]
    save(folder / "pending.json", pending)
    save(folder / "evidence.json", records)
    return records
