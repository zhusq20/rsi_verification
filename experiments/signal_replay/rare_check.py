"""Repeat every case for the rare residual successes, including larger legal instances."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import os
import tempfile

from batch_judge import private_runner
from diagnostics import RESULTS, SCORES, write_csv, table
from extended_checks import LABELS, additional, digest, panels
from freeze import HERE, SEED
from paid_worker import extract
import rare_inputs
from resample import STREAM, FRESH_STREAMS, FOLDER, FOLLOWUP
from selection import BOTH, read, save, records, sha
from small_train import inputs

SAMPLE = RESULTS / "train-small/resampling"
GAP = RESULTS / "missing"
DEST = RESULTS / "rare"
PLAN = HERE / "protocol/RARE_zh.md"


def digest_text(v):
    return hashlib.sha256(v.encode()).hexdigest()


def prepare():
    data = panels()
    extra = additional()
    small = inputs()
    cases = rare_inputs.cases()
    tests = {}
    meta = []
    for k, examples in cases.items():
        which, q = data[k]
        assert which == "training" and not extra[k]["private"]
        t = dict(
            original=q["examples"] + q["hidden"],
            small=small[k],
            extended=extra[k]["generated"],
        )
        known = {tuple(x.split()): f for f in t for x, y in t[f]}
        t["scale"] = []
        for name, x, y in examples:
            old = known.get(tuple(x.split()), "")
            meta.append(
                dict(
                    id=k,
                    name=name,
                    input=digest_text(x),
                    answer=digest_text(y),
                    input_bytes=len(x.encode()),
                    answer_bytes=len(y.encode()),
                    overlap=old,
                )
            )
            t["scale"].append((x, y))
        tests[k] = t
    write_csv(DEST / "new.csv", meta, freeze=True)
    save(
        DEST / "plan.json",
        dict(
            plan=sha(PLAN),
            cases=sha(HERE / "rare_inputs.py"),
            added=sha(DEST / "new.csv"),
            original=sha(RESULTS / "train-small/frozen.json"),
            sources={f: sha(GAP / f / "proof.json") for f in ("base", "fresh")},
        ),
        freeze=True,
    )
    print(
        "inputs",
        len(meta),
        "overlap",
        [(r["id"], r["name"], r["overlap"]) for r in meta if r["overlap"]],
        flush=True,
    )
    return tests


def collect(tests):
    selected = []
    programs = {}
    for part in ("base", "fresh"):
        raw = SCORES / ("resample" if part == "base" else part)
        trajectory = read(raw / "trajectory.json")
        streams = [STREAM] if part == "base" else FRESH_STREAMS
        folder = FOLDER if part == "base" else FOLLOWUP
        results = {r["program"]: r for r in table(raw / "judgments.csv")}
        small = read(SAMPLE / part / "small.json")
        path = GAP / part / "joined.csv"
        assert read(GAP / part / "proof.json")["files"][path.name] == sha(path)
        wanted = [z for z in table(path) if int(z["remaining"]) and int(z["any_small"])]
        assert set(z["id"] for z in wanted) <= tests.keys()
        for z in wanted:
            k, s, j, b, m = (
                z["id"],
                int(z["step"]),
                int(z["show"]),
                int(z["stream"]),
                z["mode"],
            )
            prefix = "" if part == "base" else f"stream{streams.index(b) + 1}-"
            f = folder / f"{prefix}{m}-{s}.jsonl"
            assert sha(f) == trajectory["steps"][s - 301]["draws"][prefix + m]
            subset = [r for r in records(f) if r["id"] == k and int(r["show"]) == j]
            assert len(subset) == 4
            first = None
            ok = 0
            for i, r in enumerate(subset):
                if r["tests"] != BOTH:
                    continue
                h = digest([k, extract(r)])
                if first is None:
                    first = i
                if not int(results[h]["strict"]) or set(small[h]) != {"P"}:
                    continue
                ok += 1
                assert programs.setdefault(h, (k, extract(r))) == (k, extract(r))
                selected.append(
                    dict(
                        family=part,
                        id=k,
                        step=s,
                        show=j,
                        stream=b,
                        mode=m,
                        slot=i,
                        program=h,
                        first=int(first == i),
                    )
                )
            assert ok >= 1
    write_csv(DEST / "answers.csv", selected, freeze=True)
    save(
        DEST / "frozen.json",
        dict(
            plan=sha(DEST / "plan.json"),
            answers=sha(DEST / "answers.csv"),
            programs=len(programs),
            draws=len(selected),
        ),
        freeze=True,
    )
    print("qualifying", len(selected), "programs", len(programs), flush=True)
    return programs


def execute(tests, programs, workers, repeat):
    suffix = "-repeat" if repeat else ""
    with tempfile.TemporaryDirectory() as tmp, ThreadPoolExecutor(workers) as pool:
        run = private_runner(tmp)
        work = {}
        for h, (k, code) in sorted(programs.items()):
            work[h] = {
                f: [pool.submit(run, code, t) for t in tc] for f, tc in tests[k].items()
            }
        checked = []
        for h, sets in work.items():
            vals = {f: "".join(LABELS[j.result()] for j in s) for f, s in sets.items()}
            checked.append(dict(id=programs[h][0], program=h, **vals))
    f = DEST / f"checks{suffix}.csv"
    write_csv(f, checked, freeze=True)
    changes = []
    if repeat:
        for a, b in zip(checked, table(DEST / "checks.csv"), strict=True):
            assert a["program"] == b["program"]
            if a != b:
                changes.append(a["program"])
    save(
        f.with_suffix(".json"),
        dict(
            frozen=sha(DEST / "frozen.json"),
            checks=sha(f),
            executions=sum(
                len(r[t])
                for r in checked
                for t in ("original", "small", "extended", "scale")
            ),
            changed=changes,
        ),
        freeze=True,
    )
    for r in checked:
        print(
            "repeat" if repeat else "first",
            r["id"],
            r["program"][:8],
            "".join(
                "P" if set(r[t]) <= {"P"} else "-"
                for t in ("original", "small", "extended")
            ),
            r["scale"],
            flush=True,
        )


def main(stage, workers):
    assert SEED == 42 and not os.environ["CUDA_VISIBLE_DEVICES"]
    tests = prepare()
    if stage == "prepare":
        return
    jobs = collect(tests)
    for repeat in (False, True):
        execute(tests, jobs, workers, repeat)


if __name__ == "__main__":
    arg = argparse.ArgumentParser()
    arg.add_argument("stage", choices=["prepare", "check"])
    arg.add_argument("--workers", type=int, default=5)
    a = arg.parse_args()
    main(a.stage, a.workers)
