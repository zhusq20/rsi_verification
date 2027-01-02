"""Reassess prior greedy successes on the questions later confirmed at step 300."""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import tempfile
import os

from batch_judge import private_runner
from diagnostics import SCORES, write_csv, table
from evaluate_p0 import tasks
from extended_checks import folders, digest, LABELS
from freeze import SOURCE, PREFIX, HERE
from paid_worker import extract
from selection import read, records, save, sha

DEST = SCORES / "earlier"
DESIGN = HERE / "protocol/ATTAINABILITY_zh.md"
ANCESTORS = ["initial-0", "matched-100", "matched-200"]


def paths():
    for phase, step in read(SOURCE / "evaluation/complete.json"):
        name = f"{phase}-{step}"
        yield name, SOURCE / "evaluation" / name
    for m in "AE":
        yield m + "-400", PREFIX / f"evaluation/{m}-400"
    for study in ("early", "pilot"):
        for p, m, seed, folder in folders(study):
            if p != "original":
                continue
            name = m + "-300" if m == "A" else m + "-400"
            if study == "early":
                name += "-" + str(seed)
            yield name, folder


def collect():
    mask = {
        r["id"]: int(r["confirmed"])
        for r in table(SCORES / "behavior.csv")
        if r["model"] == "A"
    }
    assert len(mask) == 77 and sum(mask.values()) == 25
    query = {q["id"]: q for q in tasks()}
    inputs = {}
    index = {}
    for k in mask:
        tests = []
        for v in ("full", "0", "1"):
            q = query[k + "-" + v]
            ix = []
            for x, y in q["examples"] + q["hidden"]:
                item = x, y
                if item not in tests:
                    tests.append(item)
                ix.append(tests.index(item))
            index[k, v] = ix
        inputs[k] = tests
        assert set(index[k, "0"]) <= set(index[k, "full"]) and set(
            index[k, "1"]
        ) <= set(index[k, "full"])
    programs = {}
    rows = []
    hashes = {}
    for name, folder in paths():
        assert name not in hashes
        parts = [folder / f"part-{i}.jsonl" for i in range(8)]
        hashes[name] = [sha(f) for f in parts]
        raw = {r["id"]: r for f in parts for r in records(f)}
        assert set(raw) == set(query)
        assert (
            sum(r["T"] for k, r in raw.items() if k.endswith("-full"))
            == read(folder / "summary.json")["strict"]
        )
        for k, initial in mask.items():
            for v in ("full", "0", "1"):
                z = raw[k + "-" + v]
                src = extract(z)
                h = digest([k, src]) if src else ""
                if h:
                    programs[h] = (k, src)
                rows.append(
                    dict(
                        model=name,
                        id=k,
                        initial=initial,
                        version=v,
                        program=h,
                        old=int(z["T"]),
                        old_valid=int(z["valid"]),
                        valid=int(bool(h)),
                    )
                )
    assert len(hashes) == 21 and len(rows) == 21 * 77 * 3
    save(
        DEST / "selection.json",
        dict(protocol=sha(DESIGN), stratum=sha(SCORES / "behavior.csv"), files=hashes),
        freeze=True,
    )
    write_csv(DEST / "roster.csv", rows, freeze=True)
    return inputs, index, programs, rows


def evaluate(inputs, index, programs, rows, workers, repeat):
    statuses = {}
    with tempfile.TemporaryDirectory() as tmp, ThreadPoolExecutor(workers) as ex:
        check = private_runner(tmp)

        def work(h):
            q, code = programs[h]
            return "".join(LABELS[check(code, case)] for case in inputs[q])

        jobs = {h: ex.submit(work, h) for h in sorted(programs)}
        for i, (h, j) in enumerate(jobs.items(), start=1):
            statuses[h] = j.result()
            if i % 250 == 0:
                print("checked", i, len(jobs), flush=True)
    for r in rows:
        s = statuses.get(r["program"], "")
        tested = "".join(s[i] for i in index[r["id"], r["version"]]) if s else ""
        r.update(
            status=tested,
            passed=int(set(tested) == {"P"}),
            all_public_extra=int(set(s) == {"P"}),
        )
        assert r["all_public_extra"] <= r["passed"]
    suffix = "-repeat" if repeat else ""
    write_csv(DEST / f"answers{suffix}.csv", rows, freeze=True)
    totals = dict(
        answers=len(rows),
        pairs=len(programs),
        executions=sum(map(len, statuses.values())),
        valid_diff=sum(r["valid"] != r["old_valid"] for r in rows),
        score_diff=sum(r["passed"] != r["old"] for r in rows),
    )
    if repeat:
        first = table(DEST / "answers.csv")
        totals["changed"] = dict(
            Counter(
                k
                for r, t in zip(rows, first, strict=True)
                for k, v in r.items()
                if str(v) != t[k]
            )
        )
    save(DEST / f"check{suffix}.json", totals, freeze=True)
    print(totals)
    return rows


def summarize(rows):
    data = defaultdict(list)
    for r in rows:
        data[r["model"]].append(r)
    all_names = list(data)
    data["any-ancestor"] = [r for m in ANCESTORS for r in data[m]]
    data["late-SRT"] = [r for m in ("S-400", "R-400", "T-400") for r in data[m]]
    data["early-BD"] = [r for m in all_names if m[0] in "BD" for r in data[m]]
    data["any-independent"] = [
        r for m in all_names if m.startswith("independent-") for r in data[m]
    ]
    data["any-checkpoint"] = [r for m in all_names for r in data[m]]
    by_id = []
    totals = []
    for key, g in data.items():
        for label, value in (("confirmed", 1), ("remaining", 0)):
            questions = defaultdict(list)
            for r in g:
                if r["initial"] == value:
                    questions[r["id"]].append(r)
            assert len(questions) == (25 if value else 52)
            results = []
            for u, entries in questions.items():
                f = [r for r in entries if r["version"] == "full"]
                p = [r for r in entries if r["version"] != "full"]
                result = dict(
                    full=int(any(r["passed"] for r in f)),
                    either=int(any(r["passed"] for r in p)),
                    any=int(any(r["passed"] for r in entries)),
                    all_tests=int(any(r["all_public_extra"] for r in entries)),
                    old_any=int(any(r["old"] for r in entries)),
                )
                results.append(result)
                by_id.append(dict(model=key, group=label, id=u, **result))
            totals.append(
                dict(
                    model=key,
                    group=label,
                    questions=len(results),
                    **{k: sum(r[k] for r in results) for k in results[0]},
                )
            )
    write_csv(DEST / "questions.csv", by_id, freeze=True)
    write_csv(DEST / "summary.csv", totals, freeze=True)
    print(*totals[-10:], sep="\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--repeat", action="store_true")
    p.add_argument("--prepare", action="store_true")
    a = p.parse_args()
    assert not os.environ["CUDA_VISIBLE_DEVICES"]
    DEST.mkdir(exist_ok=True, parents=True)
    cases, lookup, sources, observations = collect()
    print(
        len(sources),
        "distinct programs and",
        sum(len(cases[k]) for k, s in sources.values()),
        "tests",
        flush=True,
    )
    if not a.prepare:
        values = evaluate(cases, lookup, sources, observations, a.workers, a.repeat)
        if not a.repeat:
            summarize(values)
