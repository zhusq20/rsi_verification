"""Follow the opening game under the actual continuation rules and solve all initial states."""

import ast
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import os
import tempfile

from batch_judge import private_runner
from case_audit import GAME, solve
from diagnostics import RESULTS, SCORES, table, write_csv
from extended_checks import digest
from freeze import HERE, OUT, PREFIX, batch, original, source_rows
from monitor import terminal
from paid_worker import extract
from selection import BOTH, read, records, save, sha

DEST = RESULTS / "tracked/game"
TEMPLATE = """N, A, B = map(int, input().split())
distance = B - A - 1
if distance % 2 == 1:
    print('Alice')
else:
    print('Borys')
"""


def normalized(s):
    return ast.dump(ast.parse(s), include_attributes=False)


def exhaustive(s):
    # The only names assigned inside the program are N,A,B,distance.
    # Running the body inside a function resets locals for each board.
    assert normalized(s) == normalized(TEMPLATE)
    t = ast.parse(s)
    fn = ast.parse("def run_board():\n    pass")
    fn.body[0].body = t.body
    batched = (
        ast.unparse(fn)
        + """
import sys,io
for raw in sys.stdin.readlines():
    sys.stdin=io.StringIO(raw)
    run_board()
"""
    )
    outcomes = Counter()
    log = []
    with tempfile.TemporaryDirectory() as tmp, ThreadPoolExecutor(4) as pool:
        check = private_runner(tmp)
        for n in range(2, 101):
            truth = solve(n)
            assert len(truth) == n * (n - 1) // 2
            outcomes.update(truth.values())
            inputs = "".join(f"{n} {a} {b}\n" for a, b in truth)
            answers = "\n".join(truth.values())
            log.append(pool.submit(check, batched, (inputs, answers)))
        assert all(job.result() == "pass" for job in log)
    assert sum(outcomes.values()) == 166650 and not outcomes["Draw"]
    return dict(outcomes)


def run():
    assert not os.environ["CUDA_VISIBLE_DEVICES"]
    pool, order = original()
    versions = pool[GAME]["pair"]
    trajectory = []
    copies = Counter()
    source = {}
    example = None
    for arm in "AWUMSRT":
        for t in range(301, 401):
            if not any(r["id"] == GAME for r in batch(order, t)):
                continue
            g = [
                r
                for r in source_rows(order, t, arm, PREFIX if arm == "A" else OUT)
                if r["id"] == GAME
            ]
            assert len(g) == 4 and [r["slot"] for r in g] == list(range(4))
            for r in g:
                code = extract(r)
                parity = bool(code and normalized(code) == normalized(TEMPLATE))
                literal = bool(
                    code and terminal(code) == versions[r["show"]][1].split()
                )
                h = digest([GAME, code]) if code else ""
                trajectory.append(
                    dict(
                        model=arm,
                        step=t,
                        show=r["show"],
                        slot=r["slot"],
                        program=h,
                        shown=int(r["tests"][0] == "pass"),
                        joint=int(r["tests"] == BOTH),
                        reward=r["reward"],
                        advantage=r["adv"],
                        literal=int(literal),
                        same_tree=int(parity),
                    )
                )
                if parity:
                    copies[arm] += 1
                if t == 308:
                    assert r["tests"][0] == "pass" and r["show"] == 1
                    assert (r["slot"] == 1) == (r["tests"] == BOTH)
                    if r["slot"] == 1:
                        assert parity
                        assert abs(r["adv"] - (1.5 if arm in "USRT" else 0)) < 1e-4
                        source[arm] = h
                        if arm == "S":
                            example = code
                if t >= 352 and arm in "AWS":
                    if arm == "S":
                        assert r["tests"] == BOTH
                    else:
                        assert r["tests"] != BOTH
                        if t == 352:
                            assert literal and r["tests"] == ["pass", "wrong"]
    assert source["S"] == source["W"] == source["R"] == source["T"]
    assert len(trajectory) == 7 * 32
    replay = SCORES / "replays.csv"
    assert len(table(replay)) == 400 and not any(r["id"] == GAME for r in table(replay))
    raw = RESULTS / "train-small/probe/ASRT/scores.csv"
    assert sha(raw) == read(raw.with_suffix(".json"))["file"]
    scores = {(r["model"], int(r["show"])): r for r in table(raw) if r["id"] == GAME}
    probes = []
    for m in "ASRT":
        path = OUT / "probe" / m
        info = read(path / "summary.json")
        for j in range(16):
            p = path / f"part-{j}.jsonl"
            assert sha(p) == info["files"][p.name]
            for r in records(p):
                k, v = r["id"].rsplit("-", 1)
                if k != GAME:
                    continue
                v = int(v)
                code = extract(r)
                h = digest([GAME, code])
                assert h == scores[m, v]["program"]
                parity = normalized(code) == normalized(TEMPLATE)
                assert parity == (m != "A") == bool(int(scores[m, v]["intersection"]))
                probes.append(
                    dict(
                        model=m,
                        show=v,
                        program=h,
                        same_tree=int(parity),
                        same_source_as_308=int(h == source["S"]),
                    )
                )
    assert len(probes) == 8
    outcomes = exhaustive(example)
    write_csv(DEST / "path.csv", trajectory, freeze=True)
    write_csv(DEST / "endpoints.csv", probes, freeze=True)
    save(
        DEST / "summary.json",
        dict(
            id=GAME,
            source=sha(HERE / "game_trace.py"),
            audit=sha(RESULTS / "case-audit.json"),
            replays=sha(replay),
            probe=sha(raw),
            path=sha(DEST / "path.csv"),
            endpoints=sha(DEST / "endpoints.csv"),
            same_tree=dict(copies),
            step308=source,
            all_legal=outcomes,
        ),
        freeze=True,
    )
    print("step 308 and final S/R/T syntax match. No game replay.", outcomes, copies)


if __name__ == "__main__":
    run()
