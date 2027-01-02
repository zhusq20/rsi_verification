"""Validate and freeze legal stress cases before opening the source programs."""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import hashlib
import os
import tempfile

from batch_judge import private_runner
from codecontests_source import panels
from diagnostics import table, write_csv
from extended_checks import additional, digest
from freeze import HERE, OUT
from recovery_cases import proposed
from recovery_roster import DEST, DESIGN, freeze as lock_roster
from selection import save, sha, read
from small_train import inputs

CODE = HERE / "recovery_cases"
PREVIOUS = HERE / "scale_checks/train1062.py"
LOG = OUT / "recovery-scale"
PLAN = DEST / "audit-plan.json"


def text_hash(s):
    return hashlib.sha256(s.encode()).hexdigest()


def files():
    paths = sorted(CODE.glob("*.py")) + [
        HERE / "recovery_roster.py",
        HERE / "recovery_scale.py",
        HERE / "rare_inputs.py",
        PREVIOUS,
    ]
    return {str(p.relative_to(HERE)): sha(p) for p in paths}


def make():
    assert not os.environ["CUDA_VISIBLE_DEVICES"]
    lock_roster()
    roster = read(DEST / "frame.json")
    assert roster["design"] == sha(DESIGN) and roster["selected"] == sha(
        DEST / "selected.csv"
    )
    data, more, small = panels(), additional(), inputs()
    cases = proposed()
    assert sorted(cases) == roster["queries"]
    info = []
    grouped = {}
    for k, examples in cases.items():
        part, task = data[k]
        assert part == "training" and not more[k]["private"]
        prior = {
            "public": task["examples"],
            "ten": task["hidden"],
            "small": small[k],
            "expanded": more[k]["generated"],
        }
        seen = {}
        for f, seq in prior.items():
            for x, y in seq:
                seen.setdefault(tuple(x.split()), set()).add(f)
        keep = []
        local = set()
        for name, x, y in examples:
            key = tuple(x.split())
            assert key not in local
            local.add(key)
            duplicate = " ".join(sorted(seen.get(key, ())))
            info.append(
                dict(
                    id=k,
                    name=name,
                    input=text_hash(x),
                    answer=text_hash(y),
                    input_bytes=len(x.encode()),
                    answer_bytes=len(y.encode()),
                    overlap=duplicate,
                    ambiguous_bound=int(k == "train1527" and name.endswith("-large")),
                )
            )
            if not duplicate:
                keep.append((name, x, y))
        assert keep
        grouped[k] = keep
    return cases, info, grouped


def control_code(k):
    if k == "train1062":
        return PREVIOUS.read_text()
    return (CODE / "controls.py").read_text() + "\nsolve" + k[5:] + "()\n"


def controls(tests, workers):
    rows = []
    with tempfile.TemporaryDirectory() as folder, ThreadPoolExecutor(workers) as pool:
        judge = private_runner(folder)
        for i in range(2):
            futures = []
            for k, v in tests.items():
                code = control_code(k)
                for name, x, y in v:
                    futures.append((k, name, pool.submit(judge, code, (x, y))))
            for k, name, f in futures:
                result = f.result()
                if result != "pass":
                    print("Control needs checking", i, k, name, result, flush=True)
                rows.append(dict(id=k, name=name, repeat=i, result=result))
            print(
                "Control",
                i,
                Counter(r["result"] for r in rows if r["repeat"] == i),
                flush=True,
            )
    assert all(r["result"] == "pass" for r in rows)
    return rows


def prepare(mode, workers):
    before = files()
    all_cases, meta, tests = make()
    print(
        "Proposed",
        len(meta),
        "New",
        sum(map(len, tests.values())),
        Counter(x["overlap"] for x in meta),
    )
    print("Coverage", {k: len(v) for k, v in tests.items()})
    if mode == "preview":
        return tests
    if mode in ("control", "freeze"):
        trace = controls(all_cases, workers)
        if mode == "control":
            return tests
        assert before == files()
        write_csv(DEST / "control.csv", trace, freeze=True)
    write_csv(DEST / "inputs.csv", meta, freeze=True)
    plan = dict(
        frame=sha(DEST / "frame.json"),
        scripts=before,
        checks=sha(DEST / "inputs.csv"),
        controls=sha(DEST / "control.csv"),
        tests=digest(tests),
        counts={k: len(v) for k, v in tests.items()},
    )
    if mode == "freeze":
        save(PLAN, plan, freeze=True)
    assert read(PLAN) == plan
    trace = table(DEST / "control.csv")
    assert len(trace) == 2 * len(meta) and all(r["result"] == "pass" for r in trace)
    print("Verified", sha(PLAN))
    return tests


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=["preview", "control", "freeze", "verify"])
    p.add_argument("--workers", type=int, default=4)
    args = p.parse_args()
    prepare(args.mode, args.workers)
