"""Re-execute frozen programs on extra upstream tests. No model or reference solution."""

import argparse
import hashlib
import json
import os
import tempfile
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

from archive_audit import TRACKS, DEST as HISTORY, legacy, track
from batch_judge import private_runner
from codecontests_source import CACHE, DEST, normalize, panels
from diagnostics import table, write_csv
from freeze import original, SEED, OUT, PREFIX, RUNS
from paid_worker import extract
from selection import BOTH, read, records, save, sha
from upstream_cases import test_input

LABELS = {"pass": "P", "wrong": "W", "runtime": "R", "timeout": "T"}


def digest(o):
    return hashlib.sha256(json.dumps(o).encode()).hexdigest()


def additional():
    data = panels()
    cases = {k: {} for k in data}
    for kind in ("generated", "private"):
        totals = read(DEST / f"{kind}.json")
        for s, h in totals["shards"].items():
            path = CACHE / kind / f"{s}.json"
            assert sha(path) == h
            for k, tests in read(path).items():
                _, q = data[k]
                known = {test_input(x) for x, y in q["examples"] + q["hidden"]}
                fresh = {}
                for x, y in tests:
                    i = test_input(x)
                    if i in known:
                        continue
                    assert i not in fresh or normalize(fresh[i]) == normalize(y)
                    fresh.setdefault(i, y)
                cases[k][kind] = [(x + "\n", y) for x, y in fresh.items()]
        assert (
            sum(len(t[kind]) for t in cases.values()) == totals["totals"]["additional"]
        )
    return cases


def source_programs():
    """Reconstruct the primary history and all other slices using their saved hashes."""
    pool, base = original()
    programs = {}
    for arm, seed in TRACKS:
        track(pool, base, arm, seed, programs)
    later = table(HISTORY / "checks.csv")
    assert set(programs) == {r["program"] for r in later}
    extra = table(HISTORY / "earlier-checks.csv")
    checks = {r["program"]: r for r in later + extra}
    assert len(checks) == len(later) + len(extra) == 5889
    tasks = {r["id"] for r in table(HISTORY / "earlier-candidates.csv")}
    for step in range(1, 201):
        for r in legacy(base, "matched", step):
            if r["id"] not in tasks or r["tests"] != BOTH:
                continue
            code = extract(r)
            h = digest([r["id"], code])
            if h in checks:
                programs.setdefault(h, (r["id"], code))
    assert set(checks) == set(programs)
    request = {}
    rows = []
    for h, c in checks.items():
        k, code = programs[h]
        assert k == c["id"] and h == digest([k, code])
        strict = int(c["strict"])
        if strict:
            request[h] = (k, code, True)
        rows.append(dict(program=h, id=k, strict=strict))
    return request, rows


def folders(mode):
    if mode == "early":
        for seed in (42, 142, 242):
            root = PREFIX if seed == 42 else RUNS / f"p0-codecontests-bd01-s{seed}"
            for m in "BD":
                yield "original", m, seed, root / f"evaluation/{m}-400"
                yield (
                    "supplement",
                    m,
                    seed,
                    RUNS / f"p0-codecontests-bd01/fresh/{seed}-{m}",
                )
    elif mode == "pilot":
        for m in "ASRT":
            for panel in ("original", "supplement"):
                directory = (
                    PREFIX / "evaluation/A-300"
                    if m == "A" and panel == "original"
                    else OUT / panel / m
                )
                yield panel, m, SEED, directory
    elif mode.startswith(("controls-", "replica-")):
        from scoring_context import NEW, development_mode

        panel = mode.split("-")[-1]
        assert panel in ("original", "supplement") and mode == development_mode(panel)
        for m in NEW:
            yield panel, m, SEED, OUT / panel / m
    else:
        raise ValueError(mode)


def full_programs(cases, mode):
    request = {}
    rows = []
    for panel, m, seed, folder in folders(mode):
        summary = read(folder / "summary.json")
        outputs = []
        for i in range(8 if panel == "original" else 4):
            path = folder / f"part-{i}.jsonl"
            assert sha(path) == summary["files"][path.name]
            for r in records(path):
                if panel == "original" and not r["id"].endswith("-full"):
                    continue
                k = r["id"].removesuffix("-full")
                assert k in cases
                source = extract(r)
                assert bool(source) == r["valid"]
                h = digest([k, source]) if source else ""
                if source and (r["T"] or cases[k]["private"]):
                    request[h] = (
                        k,
                        source,
                        bool(r["T"] or request.get(h, (0, 0, False))[2]),
                    )
                outputs.append(
                    dict(
                        panel=panel,
                        model=m,
                        seed=seed,
                        id=k,
                        program=h,
                        strict=int(r["T"]),
                        valid=int(r["valid"]),
                    )
                )
        assert len(outputs) == (214 if panel == "original" else 256)
        assert sum(x["strict"] for x in outputs) == summary["strict"]
        rows.extend(outputs)
        print("frozen program set", panel, m, seed, len(outputs), flush=True)
    return request, rows


def run_checks(jobs, cases, mode, workers, repeat):
    """Use short circuit only for the conjunction. Always grade new private cases when applicable."""
    folder = CACHE / f"expanded-{mode}" / ("repeat" if repeat else "initial")
    folder.mkdir(exist_ok=True, parents=True)
    tests = digest(cases)
    ordered = sorted(jobs)
    print(
        "unique programs", len(ordered), "will use", workers, "CPU workers", flush=True
    )
    results = {}
    with tempfile.TemporaryDirectory() as tmp, ThreadPoolExecutor(workers) as executor:
        check = private_runner(tmp)

        def one(tag):
            k, program, strict = jobs[tag]
            assert digest([k, program]) == tag
            private = "".join(LABELS[check(program, t)] for t in cases[k]["private"])
            gen = ""
            if strict and set(private) <= {"P"}:
                for case in cases[k]["generated"]:
                    gen += LABELS[check(program, case)]
                    if gen[-1] != "P":
                        break
            return dict(id=k, private=private, generated=gen)

        # A slow but passing program should not leave the other workers idle
        # at a group boundary. Persist in a stable order regardless of timing.
        pending = {}
        for i in range(0, len(ordered), 50):
            if not (folder / f"batch-{i}.json").exists():
                for tag in ordered[i : i + 50]:
                    pending[tag] = executor.submit(one, tag)
        for i in range(0, len(ordered), 50):
            tags = ordered[i : i + 50]
            path = folder / f"batch-{i}.json"
            plan = digest([tests, [[h, jobs[h][-1]] for h in tags]])
            if not path.exists():
                checked = {tag: pending[tag].result() for tag in tags}
                save(path, dict(plan=plan, checked=checked), freeze=True)
            record = read(path)
            assert record["plan"] == plan and set(record["checked"]) == set(tags)
            results.update(record["checked"])
            print("checked", len(results), "/", len(ordered), flush=True)
    return results


def join(rows, checks, cases, mode, repeat):
    records_out = []
    for initial in rows:
        k = initial["id"]
        h = initial["program"]
        result = checks.get(h, dict(id=k, private="", generated=""))
        assert result["id"] == k
        n = len(cases[k]["private"])
        g = len(cases[k]["generated"])
        p = result["private"]
        a = result["generated"] if initial["strict"] else ""
        assert len(p) == (n if h else 0)
        if initial["strict"] and p == "P" * n:
            assert len(a) == g or (a and a[-1] != "P")
        passed = int(bool(initial["strict"]) and p == "P" * n and a == "P" * g)
        records_out.append(
            dict(
                **initial,
                private_n=n,
                private_status=p,
                private_pass=int(p == "P" * n) if n else "",
                generated_n=g,
                generated_status=a,
                expanded=passed,
            )
        )
    suffix = "-repeat" if repeat else ""
    path = DEST / f"expanded-{mode}{suffix}.csv"
    write_csv(path, records_out)
    meta = dict(
        tests_sha=digest(cases),
        checked=len(checks),
        executions=sum(
            len(v["private"]) + len(v["generated"]) for v in checks.values()
        ),
        rows=len(rows),
        initial=sum(v["strict"] for v in rows),
        expanded=sum(v["expanded"] for v in records_out),
        outcomes=sha(path),
    )
    if repeat:
        before = table(DEST / f"expanded-{mode}.csv")
        changes = Counter()
        for r, q in zip(records_out, before, strict=True):
            assert (r["id"], r["program"]) == (q["id"], q["program"])
            for key in (
                "private_status",
                "generated_status",
                "private_pass",
                "expanded",
            ):
                changes[key] += int(str(r[key]) != q[key])
        meta.update(differences=dict(changes))
    print(mode, meta, flush=True)
    save(path.with_suffix(".json"), meta)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("archive", "early", "pilot"))
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--repeat", action="store_true")
    a = parser.parse_args()
    assert not os.environ["CUDA_VISIBLE_DEVICES"] and 1 <= a.workers <= 16
    cases = additional()
    jobs, rows = (
        source_programs() if a.mode == "archive" else full_programs(cases, a.mode)
    )
    checks = run_checks(jobs, cases, a.mode, a.workers, a.repeat)
    join(rows, checks, cases, a.mode, a.repeat)
