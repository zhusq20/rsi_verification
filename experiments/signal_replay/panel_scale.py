"""Lock development stress inputs and positive controls before fetching candidate code."""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import hashlib
import os
import tempfile

from batch_judge import private_runner
from codecontests_source import panels
from diagnostics import RESULTS, table, write_csv
from extended_checks import additional, digest
from freeze import HERE
from panel_cases import REGISTRY, make, reference
from panel_roster import DESIGN, DEST, PANELS, PRIMARY, FACTOR, prepare as roster
from selection import read, records, save, sha


def inputs_hash(x):
    return hashlib.sha256(x.encode("utf-8")).hexdigest()


def files(panel):
    paths = [
        HERE / "panel_roster.py",
        HERE / "panel_scale.py",
        HERE / "panel_cases/__init__.py",
        HERE / f"panel_cases/{panel}.py",
    ]
    return {str(p.relative_to(HERE)): sha(p) for p in paths}


def prepare_data(panel, preview):
    assert not os.environ["CUDA_VISIBLE_DEVICES"]
    ids = set(roster(panel))
    design = read(DEST / panel / "frame.json")
    assert ids == set(design["questions"]) and design["study"] == sha(DESIGN)
    data, extra = panels(), additional()
    small = defaultdict(list)
    sources = {}
    for base in (PRIMARY, FACTOR):
        path = base / panel / "cases.jsonl"
        sources[str(path.relative_to(RESULTS))] = sha(path)
        for r in records(path):
            small[r["id"]].append((r["input"], r["expected"]))
    proposed = make(panel)
    assert set(proposed) <= ids
    if not preview:
        assert ids == set(proposed), sorted(ids - set(proposed))
    checks, methods, inputs = [], [], {}
    for k, cases in sorted(proposed.items()):
        question = data[k][1]
        method, _, solve, empty = REGISTRY[k]
        source = reference(k)
        compile(source, "control.py", "exec")
        old = {
            "public": question["examples"],
            "hidden": question["hidden"],
            "small": small[k],
            "generated": extra[k]["generated"],
            "private": extra[k]["private"],
        }
        seen = defaultdict(set)
        # Use only public examples and previously published hand checks to
        # validate the solver. Old undisplayed inputs enter deduplication only.
        verified = Counter()
        for tag, seq in old.items():
            for x, y in seq:
                seen[inputs_hash(" ".join(x.split()))].add(tag)
                if tag in ("public", "small") and cases:
                    assert str(solve(x)).split() == y.split(), (k, tag, verified[tag])
                    verified[tag] += 1
        inputs[k] = []
        for name, x, y in cases:
            assert 0 < len(y.encode()) < 2**20 and x.endswith("\n") and y.endswith("\n")
            duplicate = sorted(seen.get(inputs_hash(" ".join(x.split())), ()))
            checks.append(
                dict(
                    id=k,
                    name=name,
                    input=inputs_hash(x),
                    answer=inputs_hash(y),
                    input_bytes=len(x.encode()),
                    answer_bytes=len(y.encode()),
                    overlap=" ".join(duplicate),
                )
            )
            if not duplicate:
                inputs[k].append((name, x, y))
        if not (inputs[k] or empty):
            raise ValueError("No new stress inputs for " + k)
        methods.append(
            dict(
                id=k,
                public=verified["public"],
                small=verified["small"],
                method=method,
                proposed=len(cases),
                added=len(inputs[k]),
                reason="" if inputs[k] else empty,
                source=inputs_hash(source),
            )
        )
    print("Missing", sorted(ids - set(proposed)), flush=True)
    print(
        "Candidates",
        len(checks),
        "overlap",
        Counter(r["overlap"] for r in checks),
        flush=True,
    )
    print(
        "New",
        sum(len(a) for a in inputs.values()),
        "questions",
        sum(bool(a) for a in inputs.values()),
        "empty",
        [k for k, a in inputs.items() if not a],
        flush=True,
    )
    return proposed, checks, methods, sources, inputs


def run_controls(proposed, workers):
    results = []
    with tempfile.TemporaryDirectory() as tmp:
        judge = private_runner(tmp)
        with ThreadPoolExecutor(workers) as pool:
            for i in (0, 1):
                pending = []
                for k, cases in proposed.items():
                    code = reference(k)
                    for name, x, y in cases:
                        pending.append((k, name, pool.submit(judge, code, (x, y))))
                for k, name, job in pending:
                    state = job.result()
                    if state != "pass":
                        print("Control", k, name, state, flush=True)
                    results.append(dict(id=k, name=name, repeat=i, result=state))
                print(
                    "Run",
                    i,
                    Counter(r["result"] for r in results if r["repeat"] == i),
                    flush=True,
                )
    assert all(r["result"] == "pass" for r in results)
    return results


def prepare(panel, mode, workers=6):
    paths = files(panel)
    root = DEST / panel
    proposed, checks, methods, sources, inputs = prepare_data(panel, mode == "preview")
    if mode == "preview":
        return inputs
    if mode in ("control", "freeze"):
        audit = run_controls(proposed, workers)
        assert paths == files(panel)
        if mode == "control":
            return inputs
        write_csv(root / "control.csv", audit, freeze=True)
    write_csv(root / "inputs.csv", checks, freeze=True)
    write_csv(root / "methods.csv", methods, freeze=True)
    trace = table(root / "control.csv")
    assert len(trace) == 2 * len(checks) and all(r["result"] == "pass" for r in trace)
    record = dict(
        frame=sha(root / "frame.json"),
        scripts=paths,
        prior=sources,
        files={t: sha(root / t) for t in ("inputs.csv", "methods.csv", "control.csv")},
        counts={k: len(v) for k, v in inputs.items()},
        tests=digest(inputs),
    )
    target = root / "audit-plan.json"
    if mode == "freeze":
        save(target, record, freeze=True)
    assert read(target) == record and files(panel) == paths
    print("Verified", panel, sha(target), flush=True)
    return inputs


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("panel", choices=PANELS)
    ap.add_argument("mode", choices=("preview", "control", "freeze", "verify"))
    ap.add_argument("--workers", type=int, default=6)
    args = ap.parse_args()
    prepare(args.panel, args.mode, args.workers)
