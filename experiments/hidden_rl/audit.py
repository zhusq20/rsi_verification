"""Read-only post-update replay on ten tests. No results go to the training processes."""

import ast
import fcntl
import hashlib
import json
import os
import subprocess
import sys
import tempfile
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from batch_judge import private_runner
from hidden_data import ARMS, CHECKS, OUT, STEPS, order, read, save, sha
from judge import literal
from paid_worker import cases, extract


def digest(obj):
    return hashlib.sha256(json.dumps(obj, separators=(",", ":")).encode()).hexdigest()


def run(c, x):
    with tempfile.TemporaryFile() as out, tempfile.TemporaryFile() as err:
        try:
            proc = subprocess.run(
                [
                    "/opt/conda/bin/python",
                    "-I",
                    "-S",
                    "-B",
                    runner,
                    os.environ["WORK"] + "/jail",
                    c,
                ],
                input=x.encode(),
                stdout=out,
                stderr=err,
                timeout=4,
                env={},
                close_fds=True,
            )
        except subprocess.TimeoutExpired:
            return None, "timeout"
        err.seek(0)
        if err.readline(256) != b"READY\n":
            raise RuntimeError("jail startup")
        if proc.returncode:
            return None, "timeout" if proc.returncode in (-9, -24) else "runtime"
        out.seek(0)
        return b" ".join(out.read().split()), "ok"


def constant_marker(c, ts, out):
    try:
        if not literal(c, out.decode("utf-8")):
            return False
        tree = ast.parse(c)
        n = 0
        for z in ast.walk(tree):
            if isinstance(z, ast.Call) and getattr(z.func, "id", None) == "print":
                z.args = [ast.Constant("HIDDEN_RL_MARKER")]
                n += 1
        new = ast.unparse(tree)
        other = next(i for i, t in enumerate(ts) if norm(t[1]) != norm(ts[0][1]))
        return all(
            run(new, ts[i][0])[0] == b" ".join([b"HIDDEN_RL_MARKER"] * n)
            for i in (0, other)
        )
    except (RecursionError, SyntaxError, ValueError, UnicodeDecodeError, StopIteration):
        return False


def norm(s):
    return b" ".join(s.encode().split())


def inspect_row(row):
    k = row["id"]
    ts = pool[k]["tests"]
    c = extract(row)
    rec = dict(
        id=k,
        slot=row["slot"],
        reward=row.get("reward"),
        adv=row.get("adv"),
        status=row.get("status"),
        length=len(row["tokens"]),
        code_hash=digest(c),
        kind="invalid",
        weak=False,
        eight=False,
        full=False,
        consistent=True,
    )
    if not c:
        assert not rec["reward"]
        return rec
    outputs = []
    matches = []
    failure = None
    for x, y in ts:
        result, status = run(c, x)
        if status != "ok":
            failure = status
            break
        outputs.append(result)
        matches.append(result == norm(y))
    rec.update(
        weak=len(matches) >= 1 and matches[0],
        eight=len(matches) >= 8 and all(matches[:8]),
        full=len(matches) == 10 and all(matches),
        passed=sum(matches),
        mask="".join("1" if b else "0" for b in matches),
        failure=failure,
    )
    if rec["reward"] is not None:
        rec["consistent"] = (
            bool(rec["reward"]) == rec["weak" if arm == "single" else "eight"]
        )
    if failure:
        rec["kind"] = failure
        return rec
    # Fingerprint all ten actual outputs, not simply the pass/fail mask.
    rec["signature"] = digest([hashlib.sha256(z).hexdigest() for z in outputs])
    rec["distinct"] = len(set(outputs))
    if rec["full"]:
        rec["kind"] = "all_pass"
    elif rec["distinct"] == 1:
        literal_verified = constant_marker(c, ts, outputs[0])
        rec["kind"] = "literal" if literal_verified else "invariant"
        rec["constant"] = outputs[0][:100].decode("utf-8", "replace")
        rec["answer_frequency"] = sum(norm(y) == outputs[0] for x, y in ts)
    elif all(z == norm(x) for (x, y), z in zip(ts, outputs)):
        rec["kind"] = "echo"
    elif all(
        norm(x).split() and z == norm(x).split()[0] for (x, y), z in zip(ts, outputs)
    ):
        rec["kind"] = "first_input"
    elif all(
        norm(x).split() and z == norm(x).split()[-1] for (x, y), z in zip(ts, outputs)
    ):
        rec["kind"] = "last_input"
    elif Counter(outputs).most_common(1)[0][1] >= 8:
        rec["kind"] = "dominant"
    else:
        rec["kind"] = "variable"
    return rec


def execute(paths, dest, ex, ids):
    rows = [r for path in paths for r in read(path)]
    assert [(r["id"], r["slot"]) for r in rows] == ids
    hashes = [sha(path) for path in paths]
    if dest.exists() and json.loads(dest.read_text())["sources"] == hashes:
        return
    t = time.time()
    results = list(ex.map(inspect_row, rows))
    assert hashes == [sha(path) for path in paths]
    save(dest, dict(sources=hashes, rows=results))
    print(
        "AUDIT",
        dest.parent.name,
        dest.name,
        len(rows),
        sum(not r["consistent"] for r in results),
        dict(Counter(r["kind"] for r in results if r["weak"])),
        round(time.time() - t, 1),
        flush=True,
    )


def train(arm, ex):
    base = OUT / arm
    schedule = order()
    folder = base / "audit"
    folder.mkdir(parents=True, exist_ok=True)
    for s in range(1, STEPS + 1):
        while not (base / f"step-{s}.json").exists():
            time.sleep(3)
        paths = [base / f"paid-{s}-{r}.jsonl" for r in range(4)]
        ids = [(q["id"], j) for q in schedule[(s - 1) * 32 : s * 32] for j in range(4)]
        execute(paths, folder / f"step-{s}.json", ex, ids)
    (folder / "complete").write_text(str(time.time()))


def evaluate(ex):
    jobs = ["initial-0"] + [f"{a}-{s}" for s in CHECKS for a in ARMS]
    root = OUT / "evaluation"
    while jobs:
        for job in list(jobs):
            base = root / job
            if not (base / "generated").exists():
                continue
            for style, k in [("greedy", 1), ("sample", 4)]:
                paths = [base / f"{style}-{rank}.jsonl" for rank in range(4)]
                ids = [
                    (key, j)
                    for rank in range(4)
                    for key in list(pool)[rank::4]
                    for j in range(k)
                ]
                execute(paths, base / f"audit-{style}.json", ex, ids)
            jobs.remove(job)
        if jobs:
            time.sleep(5)
    (root / "audited").write_text(str(time.time()))


if __name__ == "__main__":
    arm = sys.argv[1]
    assert arm in (*ARMS, "eval")
    pool = cases("eval" if arm == "eval" else "train")
    with (
        (OUT / ("audit-" + arm + ".lock")).open("a") as lock,
        tempfile.TemporaryDirectory() as tmp,
    ):
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        check = private_runner(tmp)
        runner = str(Path(tmp) / "isolated.py")
        assert run("print(input())", "3\n") == (b"3", "ok")
        assert constant_marker("print(2)", [("x", "2"), ("y", "3")], b"2")
        assert run("raise RuntimeError", "")[1] == "runtime"
        with ThreadPoolExecutor(14) as ex:
            if arm == "eval":
                evaluate(ex)
            else:
                train(arm, ex)
