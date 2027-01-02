"""How much of the deficit is retrieval choice, how much is missing from the archive?

All suitable historical A responses, plus the first suitable response per prompt on
nine archived trajectories. Labels come only from training tasks, after selection.
"""

import argparse
import hashlib
import json
import os
import tempfile
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor

from diagnostics import RESULTS, grade_weights, labels, table, write_csv
from freeze import PREFIX, RUNS, SOURCE, batch, original, source_rows, verify
from rule_pairs import norm
from selection import BOTH, FIRST, LAST, groups, key, read, records, save, sha

DEST = RESULTS / "archive"
CACHE = RUNS / "replay-history-audit"
TRACKS = [
    ("A", 42),
    ("E", 42),
    ("B", 42),
    ("D", 42),
    ("B", 142),
    ("D", 142),
    ("B", 242),
    ("D", 242),
    ("matched", 42),
    ("independent", 42),
]


def legacy(schedule, arm, step):
    folder = SOURCE / arm
    rs = [r for j in range(4) for r in records(folder / f"paid-{step}-{j}.jsonl")]
    other = read(folder / f"audit/step-{step}.json")["other_in_paid_row_order"]
    assert len(rs) == len(other) == 128
    qs = batch(schedule, step)
    for i, (r, t) in enumerate(zip(rs, other, strict=True)):
        q = qs[i // 4]
        assert key(q) == key(r) and r["slot"] == i % 4 and r["pay"] == q[arm]
        paid = r["tests"][0] if r["valid"] else "invalid"
        assert (paid == "pass") == bool(r["reward"])
        r["tests"] = [paid, t] if r["pay"] == r["show"] else [t, paid]
    return rs


def track(pool, base, arm, seed, programs):
    from paid_worker import extract

    name = f"{arm}-{seed}"
    folder = PREFIX if seed == 42 else RUNS / f"p0-codecontests-bd01-s{seed}"
    schedule = base if seed == 42 else records(folder / "schedule.jsonl")
    if seed != 42:
        assert (
            sha(folder / "schedule.jsonl")
            == read(folder / "plan.json")["continuation_schedule_sha256"]
        )
    verify(schedule, list(pool))
    archive = defaultdict(list)
    trigger = Counter()
    counts = Counter()
    expected = Counter()
    success_visits = Counter()
    for s in range(201, LAST + 1):
        rows = (
            legacy(schedule, arm, s)
            if arm in ("matched", "independent")
            else source_rows(schedule, s, arm, folder, seed)
        )
        block = set()
        for k, g in groups(rows):
            if s < FIRST:
                good = [r for r in g if r["tests"] == BOTH]
                success_visits[k] += int(bool(good))
                for r in good:
                    if arm != "A" and archive[k]:
                        continue
                    code = extract(r)
                    assert code
                    tag = hashlib.sha256(json.dumps([k[0], code]).encode()).hexdigest()
                    programs.setdefault(tag, (k[0], code))
                    archive[k].append(
                        dict(
                            trajectory=name,
                            id=k[0],
                            show=k[1],
                            step=s,
                            slot=r["slot"],
                            tokens=len(r["tokens"]),
                            program=tag,
                        )
                    )
            else:
                if all(r["tests"][0] == "pass" and r["tests"] != BOTH for r in g):
                    trigger[k] += 1
                    counts["stalled"] += 1
                    if k in archive:
                        counts["covered"] += 1
                        block.add(k)
        if s >= FIRST:
            counts["capped"] += min(len(block), 2)
            expected.update(grade_weights(archive, block))
    rows = []
    for k, items in archive.items():
        for i, it in enumerate(items):
            rows.append(
                dict(
                    **it,
                    first=int(i == 0),
                    visits=success_visits[k],
                    requests=trigger[k],
                    expected_slots=expected[k],
                )
            )
    assert abs(sum(expected.values()) - 200) < 1e-8
    print("frozen", name, len(archive), len(rows), dict(counts), flush=True)
    return rows, dict(counts)


def grade(programs, workers, recheck=False):
    from batch_judge import private_runner

    assert not os.environ["CUDA_VISIBLE_DEVICES"]
    raw = RUNS / "qwen3-400/code_formation.jsonl"
    assert (
        sha(raw) == "bd8cade7a0374ee33b4f8abfcb8d1df7d1760dac400ce7ec919faff6a664aa6a"
    )
    pool, _ = original()
    data = {q["id"]: q for q in records(raw) if q["id"] in pool}
    for k, q in data.items():
        test = {norm(x) for x, y in q["hidden"]}
        assert len(test) == len(q["hidden"]) == 10 and test.isdisjoint(
            norm(x) for x, y in q["examples"]
        )
        assert all(t in q["examples"] for t in pool[k]["pair"])
    out = CACHE / ("repeat" if recheck else "initial")
    out.mkdir(parents=True, exist_ok=True)
    tags = sorted(programs)
    results = {}
    with tempfile.TemporaryDirectory() as tmp, ThreadPoolExecutor(workers) as ex:
        check = private_runner(tmp)
        for offset in range(0, len(tags), 80):
            keys = tags[offset : offset + 80]
            path = out / f"batch-{offset}.json"
            if not path.exists():
                jobs = {}
                for h in keys:
                    k, code = programs[h]
                    q = data[k]
                    jobs[h] = [
                        ex.submit(check, code, t) for t in q["examples"] + q["hidden"]
                    ]
                results_batch = {}
                for h, job in jobs.items():
                    tests = [j.result() for j in job]
                    k = programs[h][0]
                    pos = [data[k]["examples"].index(t) for t in pool[k]["pair"]]
                    results_batch[h] = dict(
                        id=k,
                        strict=int(set(tests) == {"pass"}),
                        hidden=int(tests[-10:] == ["pass"] * 10),
                        public=int(set(tests[:-10]) == {"pass"}),
                        recheck=int(all(tests[i] == "pass" for i in pos)),
                        statuses="".join(
                            {"pass": "P", "wrong": "W", "runtime": "R", "timeout": "T"}[
                                t
                            ]
                            for t in tests
                        ),
                    )
                save(path, results_batch, freeze=True)
            batch_result = read(path)
            assert set(batch_result) == set(keys)
            results.update(batch_result)
            print("graded", len(results), "/", len(tags), flush=True)
    name = "checks-repeat.csv" if recheck else "checks.csv"
    write_csv(
        DEST / name, [dict(program=k, **v) for k, v in results.items()], freeze=True
    )


def combine():
    observations = table(DEST / "candidates.csv")
    check = {r["program"]: r for r in table(DEST / "checks.csv")}
    status = read(DEST / "coverage.json")
    old = labels()
    track_rows = []
    for name, counts in status.items():
        by = defaultdict(list)
        for r in observations:
            if r["trajectory"] != name:
                continue
            tag = r["program"]
            assert check[tag]["id"] == r["id"]
            k = r["id"], int(r["show"])
            by[k].append(
                {
                    **r,
                    **{
                        a: int(check[tag][a])
                        for a in ("strict", "hidden", "public", "recheck")
                    },
                }
            )
        first = {k: v[0] for k, v in by.items()}
        assert all(int(r["first"]) for r in first.values())
        assert sum(int(r["requests"]) for r in first.values()) == counts["covered"]
        row = dict(
            trajectory=name,
            bank=len(by),
            tasks=len({k[0] for k in by}),
            **counts,
            unique_requested=sum(int(r["requests"]) > 0 for r in first.values()),
        )
        for k in ("strict", "hidden", "recheck"):
            row[k + "_bank"] = sum(r[k] for r in first.values())
            row[k + "_covered"] = sum(r[k] * int(r["requests"]) for r in first.values())
            row[k + "_priority"] = (
                sum(r[k] * float(r["expected_slots"]) for r in first.values()) / 200
            )
            row[k + "_diff_pp"] = 100 * (
                row[k + "_priority"] - row[k + "_bank"] / len(by)
            )
        track_rows.append(row)
        if name != "A-42":
            continue
        assert len(by) == len(old) == 420 and sum(len(v) for v in by.values()) == 4662
        diffs = [
            k
            for k, r in first.items()
            if any(r[m] != old[k][m] for m in ("strict", "hidden", "public"))
        ]
        print("A audit mismatches", diffs)
        result = []
        for metric in ("strict", "hidden"):
            for weight in ("uniform", "requests", "expected_slots"):
                w = {
                    k: 1 if weight == "uniform" else float(v[0][weight])
                    for k, v in by.items()
                }
                n = sum(w.values())

                def agg(op):
                    return sum(w[k] * op([r[metric] for r in v]) for k, v in by.items())

                result.append(
                    dict(
                        outcome=metric,
                        weight=weight,
                        n=round(n, 8),
                        earliest=agg(lambda z: z[0]),
                        latest=agg(lambda z: z[-1]),
                        random_success=agg(lambda z: sum(z) / len(z)),
                        any_success_bound=agg(max),
                        all_success=agg(min),
                    )
                )
        write_csv(DEST / "choice.csv", result)
    write_csv(DEST / "trajectories.csv", track_rows)
    print(
        "programs", len(check), "tests", sum(len(r["statuses"]) for r in check.values())
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--summarize", action="store_true")
    parser.add_argument("--repeat", action="store_true")
    args = parser.parse_args()
    if not args.summarize:
        DEST.mkdir(exist_ok=True)
        pool, schedule = original()
        data = []
        programs = {}
        status = {}
        for arm, seed in TRACKS:
            rows, counts = track(pool, schedule, arm, seed, programs)
            status[f"{arm}-{seed}"] = counts
            data.extend(rows)
        write_csv(DEST / "candidates.csv", data, freeze=True)
        save(DEST / "coverage.json", status, freeze=True)
        grade(programs, args.workers, args.repeat)
    combine()


if __name__ == "__main__":
    main()
