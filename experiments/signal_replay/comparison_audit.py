"""Check the direction of relative scores using tests excluded from both training rewards."""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import os
import tempfile

from batch_judge import private_runner
from codecontests_source import panels
from comparison_flow import classify
from diagnostics import RESULTS, table, write_csv
from extended_checks import digest, LABELS
from freeze import PREFIX, HERE, OUT, original, source_rows
from legal_audit import read_cases, frame
from paid_worker import extract
from selection import BOTH, FIRST, LAST, groups, read, save, sha
from upstream_cases import test_input

DESIGN = HERE / "protocol/COMPARISON_AUDIT_zh.md"
DEST = RESULTS / "comparisons"
CACHE = OUT / "comparisons"
STUDIES = ("AS", "RT", "WUM")
TESTS = ("extra", "public", "constructed")


def audit_inputs():
    pool, _ = original()
    small = read_cases()
    prompts = {(r["id"], int(r["show"])) for r in frame()}
    data = panels()
    inputs = {}
    for k, p in pool.items():
        assert data[k][0] == "training"
        q = data[k][1]
        extra = q["hidden"]
        remaining = [a for a in q["examples"] if a not in p["pair"]]
        assert len(remaining) == len(q["examples"]) - 2 and len(extra) == 10
        series = dict(extra=extra, public=remaining, constructed=small.get(k, []))
        seen = set()
        for t in [p["pair"], *series.values()]:
            for x, _ in t:
                raw = test_input(x)
                assert raw not in seen, (k, raw[:80])
                seen.add(raw)
        inputs[k] = series
    assert sum(bool(t["public"]) for t in inputs.values()) == 272
    assert sum(bool(t["constructed"]) for t in inputs.values()) == 85
    assert len(prompts) == 126
    return inputs, prompts


def roster(study, prompts, test_sha):
    path = DEST / study
    _, schedule = original()
    programs = {}
    log = []
    manifests = {}
    for arm in study:
        folder = PREFIX if arm == "A" else OUT
        hashes = []
        for step in range(FIRST, LAST + 1):
            batch = source_rows(schedule, step, arm, folder)
            hashes.append(read(folder / arm / f"step-{step}.json")["batch_sha"])
            for i, ((k, v), g) in enumerate(groups(batch)):
                shown = [int(r["tests"][0] == "pass") for r in g]
                joint = [int(r["tests"] == BOTH) for r in g]
                kind = classify(sum(shown), sum(joint))
                for j, r in enumerate(g):
                    code = extract(r)
                    assert bool(code) == r["valid"]
                    h = ""
                    if code:
                        h = digest([k, code])
                        if h not in programs:
                            programs[h] = (k, code)
                        assert programs[h] == (k, code)
                    log.append(
                        dict(
                            model=arm,
                            step=step,
                            group=i,
                            id=k,
                            show=v,
                            slot=j,
                            shown=shown[j],
                            joint=joint[j],
                            kind=kind,
                            program=h,
                            in_frame=int((k, v) in prompts),
                        )
                    )
        manifests[arm] = hashes
    assert len(log) == 12800 * len(study)
    write_csv(path / "answers.csv", log, freeze=True)
    save(
        path / "selection.json",
        dict(
            plan=sha(DESIGN),
            inputs=test_sha,
            batches=manifests,
            roster=sha(path / "answers.csv"),
            programs=len(programs),
            answers=len(log),
        ),
        freeze=True,
    )
    print(study, len(log), "answers", len(programs), "programs", flush=True)
    return programs


def status_file(study, repeat, root=DEST):
    return root / study / ("checks-repeat.csv" if repeat else "checks.csv")


def cached(study, repeat, test_sha, root=DEST):
    out = {}
    for previous in STUDIES[: STUDIES.index(study)]:
        p = status_file(previous, repeat, root)
        if not p.exists():
            continue
        assert read(p.parent / "selection.json")["inputs"] == test_sha
        for r in table(p):
            h = r["program"]
            assert h not in out or out[h] == r
            out[h] = r
    return out


def check(
    study,
    programs,
    inputs,
    test_sha,
    repeat,
    workers,
    *,
    root=DEST,
    cache_root=CACHE,
    tests=TESTS,
):
    previous = cached(study, repeat, test_sha, root)
    output = {}
    cache = cache_root / study / ("repeat" if repeat else "first")
    cache.mkdir(parents=True, exist_ok=True)
    keys = sorted(programs)
    chunk = 128
    todo = []
    for i in range(0, len(keys), chunk):
        tags = keys[i : i + chunk]
        loc = cache / f"rows-{i}.json"
        if loc.is_file():
            data = read(loc)
            assert test_sha == data["inputs"] and tags == sorted(data["values"])
            output.update(data["values"])
        else:
            todo.append((tags, loc))
    covered = sum(h in previous for h in keys)
    print(
        study,
        "repeat",
        repeat,
        "already checked",
        len(output),
        "earlier",
        covered,
        flush=True,
    )
    with tempfile.TemporaryDirectory() as tmp, ThreadPoolExecutor(workers) as ex:
        runner = private_runner(tmp)

        def score(series, code):
            status = ""
            for case in series:
                status += LABELS[runner(code, case)]
                if status[-1] != "P":
                    break
            return status

        def one(h):
            k, code = programs[h]
            if h in previous:
                assert previous[h]["id"] == k
                return previous[h]
            assert h == digest([k, code])
            return dict(
                program=h, id=k, **{t: score(inputs[k][t], code) for t in tests}
            )

        jobs = {ex.submit(one, h): h for tags, loc in todo for h in tags}
        pending = {loc: set(tags) for tags, loc in todo}
        lookup = {h: (tags, loc) for tags, loc in todo for h in tags}
        for f in as_completed(jobs):
            h = jobs[f]
            tags, loc = lookup[h]
            output[h] = f.result()
            pending[loc].remove(h)
            if not pending[loc]:
                save(
                    loc,
                    dict(inputs=test_sha, values={t: output[t] for t in tags}),
                    freeze=True,
                )
            if len(output) % 1000 == 0:
                print(study, "checked", len(output), len(keys), flush=True)

    # Normalize field order after recovering frozen JSON chunks.
    check_rows = []
    runs = 0
    for h in keys:
        q = output[h]
        k = programs[h][0]
        assert q["program"] == h and q["id"] == k
        for t in tests:
            n = len(inputs[k][t])
            code = q[t]
            assert code == "P" * n or (
                0 < len(code) <= n
                and code[:-1] == "P" * (len(code) - 1)
                and code[-1] in "WTR"
            )
            runs += len(code)
        check_rows.append(dict(program=h, id=k, **{t: q[t] for t in tests}))
    dest = status_file(study, repeat, root)
    write_csv(dest, check_rows, freeze=True)
    changes = []
    if repeat:
        for a, b in zip(
            table(status_file(study, False, root)), check_rows, strict=True
        ):
            assert a["id"] == b["id"] and a["program"] == b["program"]
            if a != b:
                changes.append(
                    dict(
                        program=a["program"], fields=[t for t in tests if a[t] != b[t]]
                    )
                )
    times = sum(len(output[h][t]) for h in keys if h not in previous for t in tests)
    meta = dict(
        rows=len(keys),
        reused=covered,
        executions=times,
        evaluations=runs,
        results=sha(dest),
        changed=changes,
    )
    save(dest.with_suffix(".json"), meta, freeze=True)
    print(study, str(meta)[:375], flush=True)


def main(study, workers, mode):
    assert study in STUDIES
    cases, prompts = audit_inputs()
    tests_sha = digest(cases)
    flags = {r["id"]: int(r["flag"]) for r in table(RESULTS / "validity/source.csv")}
    output = [
        dict(id=k, flagged=flags[k], **{t: len(s[t]) for t in TESTS})
        for k, s in cases.items()
    ]
    write_csv(DEST / "inputs.csv", output, freeze=True)
    programs = roster(study, prompts, tests_sha)
    for repeat in (
        [False, True]
        if mode == "both"
        else []
        if mode == "prepare"
        else [mode == "repeat"]
    ):
        check(study, programs, cases, tests_sha, repeat, workers)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("study", choices=STUDIES)
    ap.add_argument("--workers", default=6, type=int)
    ap.add_argument(
        "--mode", choices=("prepare", "check", "repeat", "both"), default="both"
    )
    args = ap.parse_args()
    assert not os.environ["CUDA_VISIBLE_DEVICES"] and 1 <= args.workers <= 12
    main(args.study, args.workers, args.mode)
