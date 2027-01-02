"""Two finite checks on training examples, including legal-input game solving.

This never executes a model response outside the existing restricted judge.
"""

import ast
import os
import tempfile
from collections import deque, Counter
from concurrent.futures import ThreadPoolExecutor

from diagnostics import RESULTS, table, write_csv, cluster
from freeze import RUNS, load, source_rows
from selection import key, records, save

GAME = "train3360"
FACTORS = "train839"


def moves(n, a, b, who):
    if who == 0:
        if a > 1:
            yield a - 1, b
        if a + 1 < b:
            yield a + 1, b
    else:
        if b < n:
            yield a, b + 1
        if a < b - 1:
            yield a, b - 1


def solve(n):
    """Retrograde solution of the finite game graph. Unknown at fixpoint would be a draw."""
    nodes = [
        (a, b, i) for a in range(1, n) for b in range(a + 1, n + 1) for i in (0, 1)
    ]
    remaining = {(a, b, i): len(list(moves(n, a, b, i))) for a, b, i in nodes}
    result = {z: False for z in nodes if not remaining[z]}
    queue = deque(result)
    while queue:
        a, b, i = queue.popleft()
        # Moves for the player who just moved are reversible.
        for x, y in moves(n, a, b, 1 - i):
            k = (x, y, 1 - i)
            if k in result:
                continue
            remaining[k] -= 1
            if not result[a, b, i]:
                result[k] = True
            elif remaining[k] == 0:
                result[k] = False
            else:
                continue
            queue.append(k)
    return {
        (a, b): "Alice"
        if result.get((a, b, 0))
        else "Borys"
        if (a, b, 0) in result
        else "Draw"
        for a, b, i in nodes
        if i == 0
    }


def cases():
    from batch_judge import private_runner
    from paid_worker import extract

    assert not os.environ["CUDA_VISIBLE_DEVICES"]
    _, pool, schedule, bank = load()
    data = {
        q["id"]: q
        for q in records(RUNS / "qwen3-400/code_formation.jsonl")
        if q["id"] in (GAME, FACTORS)
    }
    past = bank[GAME, 1]
    assert (past["step"], past["slot"]) == (222, 1)
    now = [r for r in source_rows(schedule, 352) if key(r) == (GAME, 1)]
    assert len(now) == 4 and all(
        r["tests"] == ["pass", "wrong"] and r["adv"] == 0 for r in now
    )
    qs = data[GAME]
    cases = qs["examples"] + qs["hidden"]
    board = [tuple(map(int, x.split())) for x, y in cases]
    legal = [int(2 <= n <= 100 and 1 <= a < b <= n) for n, a, b in board]
    assert all(legal[:3]) and len(legal) == 13 and sum(legal[3:]) == 4
    code = extract(past)
    # Only lift the invocation into a loop. Preserve the body and standard-input parsing.
    parsed = ast.parse(code)
    assert len(parsed.body) == 2 and isinstance(parsed.body[0], ast.FunctionDef)
    assert (
        parsed.body[0].name == "main"
        and ast.unparse(parsed.body[1]) == "if __name__ == '__main__':\n    main()"
    )
    batched = (
        ast.unparse(parsed.body[0])
        + """
import sys,io
for raw in sys.stdin.readlines():
    sys.stdin=io.StringIO(raw)
    main()
"""
    )
    report = []
    valid = []
    outcomes = Counter()
    with tempfile.TemporaryDirectory() as tmp, ThreadPoolExecutor(4) as ex:
        check = private_runner(tmp)
        for r in now + [past]:
            statuses = list(ex.map(lambda t: check(extract(r), t), cases))
            shown, other = [
                statuses[cases.index(t)] for t in reversed(pool[GAME]["pair"])
            ]
            report.append(
                dict(
                    step=r.get("step", 352),
                    slot=r["slot"],
                    shown=shown,
                    other=other,
                    public_passes=statuses[:3].count("pass"),
                    extra_passes=statuses[3:].count("pass"),
                    legal_extra_passes=sum(
                        v and t == "pass"
                        for v, t in zip(legal[3:], statuses[3:], strict=True)
                    ),
                )
            )
        for n in range(2, 101):
            expected = solve(n)
            outcomes.update(expected.values())
            x = "".join(f"{n} {a} {b}\n" for a, b in expected)
            y = "\n".join(expected.values())
            valid.append(ex.submit(check, batched, (x, y)))
        assert all(f.result() == "pass" for f in valid)
        assert outcomes.total() == 166650 and not outcomes["Draw"]
        example = bank[FACTORS, 0]
        assert (example["step"], example["slot"]) == (213, 1)
        factor_code = extract(example)
        assert all(check(factor_code, t) == "pass" for t in pool[FACTORS]["pair"])
        assert ["24\n", "3\n"] in data[FACTORS]["examples"]
        assert (
            check(factor_code, ("24\n", "1\n")) == "pass"
            and check(factor_code, ("24\n", "3\n")) == "wrong"
        )
    info = dict(
        id=GAME,
        legal_hidden=sum(legal[3:]),
        invalid_hidden=[i for i, v in enumerate(legal[3:], 1) if not v],
        known_cases=report,
        boards=len(valid),
        positions=outcomes.total(),
        outcomes=dict(outcomes),
        test="Original main() with its call placed inside a loop. Independent retrograde graph solver. All boards passed.",
        second=dict(id=FACTORS, step=213, slot=1, input=24, expected=3, actual=1),
    )
    save(RESULTS / "case-audit.json", info)
    print(info)


def additional_public():
    audit = table(RESULTS / "bank.csv")
    keep = {(r["id"], int(r["show"])) for r in audit if int(r["public_n"]) > 2}
    quality = {
        (r["id"], int(r["show"])): dict(public=int(r["public"]))
        for r in audit
        if int(r["public_n"]) > 2
    }
    assert len(keep) == 284 and all(int(r["both_recheck"]) for r in audit)
    raw = table(RESULTS / "fixed-A/prompt_weights.csv")
    weights = {
        m: {
            (r["id"], int(r["show"])): float(r[m])
            for r in raw
            if (r["id"], int(r["show"])) in keep
        }
        for m in ("bank", "covered", "target_expected", "T_draw", "R_draw")
    }
    rows = []
    for kind, ws in weights.items():
        n = sum(ws.values())
        passed = sum(v * quality[k]["public"] for k, v in ws.items())
        rows.append(
            dict(
                selection=kind,
                n=n,
                passed=passed,
                rate=passed / n,
                **cluster(ws, weights["bank"], quality, "public"),
            )
        )
    write_csv(RESULTS / "fixed-A/additional-public.csv", rows)
    print(rows[:3])


if __name__ == "__main__":
    cases()
    additional_public()
