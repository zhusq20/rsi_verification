"""Compare stored answers to sampled alternatives at matched S updates.

No development or test outcomes enter candidate membership. Two passes execute
the full original and small suites for every distinct dual-pass program, and
a separate pass rechecks the two training tests on all responses.
"""

import argparse
import json
import os
import subprocess
from collections import Counter, defaultdict

import numpy as np

from diagnostics import table, write_csv
from extended_checks import digest
from freeze import OUT, P0, load
from incremental import PREFIX, PARTS, ratio_boot, split, key
from legal_audit import execute
from paid_worker import extract
from resample import verify
from selection import BOTH, FIRST, LAST, read, records, save, sha
from slot_draw import CONFIG, STREAM, DEST, FOLDER, SAMPLES, prepared
from small_train import DEST as SMALL, inputs

ALLOCATION = DEST / "allocation.csv"
RESULT = DEST / "draws"
AUDITS = ("strict", "intersection", "joint")
BUDGETS = ("any4", "first4", "any12", "first12")
UNITS = ("R", "T", "common", "R_only", "T_only")


def roster():
    assert read(CONFIG) == prepared()
    audit = read(DEST / "audit.json")
    assert sha(ALLOCATION) == audit["files"]["allocation"]
    assert sha(PREFIX) == audit["archive"]
    allocation = {
        (int(r["step"]), key(r)): r for r in table(ALLOCATION) if r["trajectory"] == "S"
    }
    active = set()
    for step, r in enumerate(read(CONFIG)["roster"], FIRST):
        assert step == r["step"]
        for cell, records_ in r["cells"].items():
            assert len(records_) == 2
            for i, v in enumerate(records_):
                tag = (step, key(v))
                q = allocation[tag]
                assert int(q[cell]) == 1 and int(q["rank_" + cell]) == i
                assert int(q["hit"]) == v["hit"]
                active.add(tag)
    assert active == allocation.keys()
    assert (
        sum(int(t["R"]) for t in allocation.values())
        == sum(int(t["T"]) for t in allocation.values())
        == 200
    )
    assert len(active) == 300
    return allocation


def stream():
    proof = read(FOLDER / "summary.json")
    assert proof["exact"] and proof["samples"] == 3600
    assert (
        proof["manifest"] == sha(CONFIG)
        and proof["raw"] == read(OUT / "S/model-400.json")["raw"]
    )
    for s, entry, ref in zip(
        range(FIRST, LAST + 1), read(CONFIG)["roster"], proof["steps"], strict=True
    ):
        p = FOLDER / f"step-{s}.json"
        assert sha(p) == ref
        meta = read(p)
        assert entry["step"] == meta["step"] == s and meta["manifest"] == sha(CONFIG)
        assert meta["source"] == sha(OUT / f"S/batch-{s}.jsonl") == entry["batch"]
        assert meta["stats"] == read(OUT / f"S/step-{s}.json")["update"]
        path = FOLDER / f"repeat-{s}.jsonl"
        assert sha(path) == meta["samples"]
        rows = records(path)
        assert len(rows) == entry["samples"]
        verify(rows, s, [tuple(q) for q in entry["inputs"]], "repeat", STREAM)
        yield s, rows


def select(allocation, batches, bank):
    """Freeze candidate hashes, positions, cost and eligibility before extra tests."""
    programs = {}
    seen = set()
    grouped = []

    def add(r):
        assert r["tests"] == BOTH
        code = extract(r)
        assert code
        h = digest([r["id"], code])
        programs[h] = (r["id"], code)
        return h

    for s, rs in batches:
        assert len(rs) % (SAMPLES * 4) == 0
        for start in range(0, len(rs), SAMPLES * 4):
            q = key(rs[start])
            a = allocation[s, q]
            assert (s, q) not in seen
            seen.add((s, q))
            h = add(bank[q])
            for ix in range(SAMPLES):
                i = start + ix * 4
                g = rs[i : i + 4]
                assert all(key(x) == q and x["slot"] == j for j, x in enumerate(g))
                hits = [(x["slot"], add(x)) for x in g if x["tests"] == BOTH]
                grouped.append(
                    dict(
                        step=s,
                        id=q[0],
                        show=q[1],
                        R=int(a["R"]),
                        T=int(a["T"]),
                        partition=a["partition"],
                        hit=int(a["hit"]),
                        source=h,
                        replicate=ix + 1,
                        first_seed=g[0]["seed"],
                        candidates=" ".join(v for j, v in hits),
                        slots=" ".join(str(j) for j, v in hits),
                        joint_passes=len(hits),
                        invalid=sum("invalid" in x["tests"] for x in g),
                        truncated=sum(not x["stopped"] for x in g),
                        tokens=sum(len(x["tokens"]) for x in g),
                    )
                )
    assert seen == allocation.keys() and len(grouped) == len(seen) * 3
    return grouped, programs


def collect():
    a = roster()
    _, _, _, bank = load()
    grouped, programs = select(a, stream(), bank)
    write_csv(RESULT / "selection.csv", grouped, freeze=True)
    save(
        RESULT / "design.json",
        dict(
            baseline=sha(DEST / "audit.json"),
            config=sha(CONFIG),
            path=sha(FOLDER / "summary.json"),
            selection=sha(RESULT / "selection.csv"),
            small=sha(SMALL / "frozen.json"),
            identities=len(programs),
            tasks=len({r["id"] for r in grouped}),
            inputs=len({key(r) for r in grouped}),
            sampled=3600,
        ),
        freeze=True,
    )
    return grouped, programs


def recheck():
    proof = sha(RESULT / "design.json")
    target = RESULT / "pairs.json"
    if target.exists():
        assert read(target)["source"] == proof
        return read(target)
    counts = Counter()
    changed = []
    with subprocess.Popen(
        ["/opt/conda/bin/python", "-B", str(P0 / "judge_pair.py")],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        text=True,
    ) as judge:
        assert judge.stdout.readline().strip() == "READY"
        for step, rs in stream():
            req = [{k: r[k] for k in ("id", "show", "stopped", "response")} for r in rs]
            print(json.dumps(req), file=judge.stdin, flush=True)
            tests = json.loads(judge.stdout.readline())
            for r, t in zip(rs, tests, strict=True):
                a = r["tests"]
                counts.update(
                    programs=1,
                    valid=int("invalid" not in a),
                    changed=int(a != t),
                    joint_changes=int((a == BOTH) != (t == BOTH)),
                )
                if a != t:
                    changed.append(
                        dict(
                            step=step,
                            id=r["id"],
                            show=r["show"],
                            seed=r["seed"],
                            old=a,
                            new=t,
                        )
                    )
        judge.stdin.close()
        assert judge.wait(timeout=60) == 0
    assert counts["programs"] == 3600
    save(target, dict(source=proof, counts=counts, changed=changed), freeze=True)
    return read(target)


def verify_answers(programs, workers, repeat):
    from codecontests_source import panels

    cases = {
        k: q["examples"] + q["hidden"]
        for k, (part, q) in panels().items()
        if part == "training"
    }
    small = inputs()
    assert cases.keys() == small.keys()
    checks = {k: v + small[k] for k, v in cases.items()}
    print(
        "checking",
        len(programs),
        "distinct programs",
        sum(len(checks[k]) for k, v in programs.values()),
        "tests",
        flush=True,
    )
    path = RESULT / ("judgments-repeat.csv" if repeat else "judgments.csv")
    if not path.exists():
        rows = []
        ids = sorted(programs)
        for j in range(0, len(ids), 50):
            subset = {h: programs[h] for h in ids[j : j + 50]}
            p = FOLDER / ("repeat" if repeat else "first") / f"check-{j}.json"
            if not p.exists():
                save(p, execute(subset, checks, workers), freeze=True)
            answers = read(p)
            assert subset.keys() == answers.keys()
            for h, (k, v) in subset.items():
                raw = answers[h]
                assert len(raw) == len(checks[k])
                a, b = raw[: len(cases[k])], raw[len(cases[k]) :]
                rows.append(
                    dict(
                        program=h,
                        id=k,
                        original_status=a,
                        small_status=b,
                        joint=1,
                        strict=int(set(a) == {"P"}),
                        small=int(set(b) == {"P"}),
                        intersection=int(set(raw) == {"P"}),
                    )
                )
            print("checked", len(rows), flush=True)
        write_csv(path, rows, freeze=True)
    assert {r["program"] for r in table(path)} == programs.keys()
    return path


def compute(groups, checks):
    rows = []
    for i in range(0, len(groups), SAMPLES):
        chunk = groups[i : i + SAMPLES]
        g = chunk[0]
        assert [r["replicate"] for r in chunk] == list(range(1, SAMPLES + 1))
        assert all(
            key(r) == key(g) and r["step"] == g["step"] and r["source"] == g["source"]
            for r in chunk
        )
        candidates = [r["candidates"].split() for r in chunk]
        assert all(
            len(c) == r["joint_passes"] for c, r in zip(candidates, chunk, strict=True)
        )
        pool = sum(candidates, [])
        assert all(checks[h]["id"] == g["id"] for h in pool + [g["source"]])
        out = {
            k: g[k]
            for k in ("step", "id", "show", "R", "T", "partition", "hit", "source")
        }
        out.update(
            quarter=1 + (g["step"] - FIRST) // 25,
            exact=sum(h == g["source"] for h in pool),
            **{
                k: sum(r[k] for r in chunk)
                for k in ("tokens", "joint_passes", "truncated", "invalid")
            },
        )
        for metric in AUDITS:
            out[metric + "_history"] = int(checks[g["source"]][metric])
            for budget in BUDGETS:
                draws = candidates if budget.endswith("4") else [pool]
                y = [
                    int(
                        any(
                            int(checks[h][metric])
                            for h in (j[:1] if budget.startswith("first") else j)
                        )
                    )
                    for j in draws
                ]
                out[metric + "_" + budget] = sum(y) / len(y)
                out[metric + "_" + budget + "_hits"] = sum(y)
            assert (
                out[metric + "_first4"]
                <= out[metric + "_any4"]
                <= out[metric + "_any12"]
            )
            assert out[metric + "_first12"] <= out[metric + "_any12"]
        assert (
            out["joint_any4"] == out["joint_first4"]
            and out["joint_any12"] == out["joint_first12"]
        )
        assert all(
            out["intersection_" + b] <= out["strict_" + b] <= out["joint_" + b]
            for b in (*BUDGETS, "history")
        )
        rows.append(out)
    return rows


def decompose(h, c):
    a = split(h, 0)
    b = split(h, 1)
    return {t: a[t] * (1 - c) + b[t] * c for t in PARTS}


def member(row, group):
    return bool(row[group]) if group in ("R", "T") else row["partition"] == group


def counts(rows):
    """Keep both question displays and both allocation rules together on each resample."""
    keys = [key(r) for r in rows]
    w = np.array([[r[g] for r in rows] for g in "RT"])
    assert w.shape == (2, 300) and all(w.sum(axis=1) == 200)
    order = [(a, b, t) for a in AUDITS for b in BUDGETS for t in PARTS]
    y = []
    for r in rows:
        values = {
            (a, b): decompose(r[a + "_history"], r[a + "_" + b])
            for a in AUDITS
            for b in BUDGETS
        }
        y.append([values[a, b][t] for a, b, t in order])
    y = np.array(y)
    totals, exposure, diff, lo, hi = ratio_boot(keys, y, w)
    stats = []
    for i, (a, b, t) in enumerate(order):
        stats.append(
            dict(
                audit=a,
                budget=b,
                metric=t,
                R=totals[i, 0],
                T=totals[i, 1],
                R_n=int(exposure[0]),
                T_n=int(exposure[1]),
                count_gap=totals[i, 1] - totals[i, 0],
                diff=diff[i, 0],
                lo=lo[i, 0],
                hi=hi[i, 0],
            )
        )
    cuts = []
    for unit in UNITS:
        for name, f in [
            ("all", lambda r: True),
            ("trigger", lambda r: r["hit"]),
            ("other", lambda r: not r["hit"]),
            *((f"quarter_{j}", lambda r, j=j: r["quarter"] == j) for j in range(1, 5)),
        ]:
            ix = [i for i, r in enumerate(rows) if member(r, unit) and f(r)]
            if not ix:
                continue
            by = defaultdict(list)
            for k in ix:
                by[key(rows[k])].append(k)
            summed = y[ix].sum(axis=0)
            distinct = np.vstack([y[idx].max(axis=0) for idx in by.values()])
            for i, (a, b, t) in enumerate(order):
                if t == "excess":
                    continue
                cuts.append(
                    dict(
                        group=unit,
                        slice=name,
                        audit=a,
                        budget=b,
                        metric=t,
                        n=len(ix),
                        total=summed[i],
                        contribution_pp=100 * summed[i] / 200,
                        prompts=len(by),
                        ever=int((distinct[:, i] > 0).sum()),
                        tasks=len({k[0] for k in by}),
                    )
                )
    # A direct, fixed-denominator decomposition over the 100 observed steps.
    by_step = []
    for s in range(FIRST, LAST + 1):
        ix = [i for i, r in enumerate(rows) if r["step"] == s]
        assert all(w[:, ix].sum(axis=1) == 2)
        z = w[:, ix] @ y[ix]
        for i, (a, b, t) in enumerate(order):
            if t != "new":
                continue
            by_step.append(
                dict(
                    step=s,
                    audit=a,
                    budget=b,
                    R=z[0, i],
                    T=z[1, i],
                    delta=z[1, i] - z[0, i],
                    contribution_pp=100 * (z[1, i] - z[0, i]) / 200,
                )
            )
    for r in stats:
        if r["metric"] == "new":
            assert np.isclose(
                r["diff"],
                sum(
                    t["contribution_pp"]
                    for t in by_step
                    if r["budget"] == t["budget"] and r["audit"] == t["audit"]
                ),
            )
    return stats, cuts, by_step


def summarize(groups):
    left, right = [
        table(RESULT / f"judgments{suffix}.csv") for suffix in ("", "-repeat")
    ]
    differences = Counter()
    for a, b in zip(left, right, strict=True):
        assert a["program"] == b["program"] and a["id"] == b["id"]
        for field in (
            "strict",
            "small",
            "intersection",
            "original_status",
            "small_status",
        ):
            differences[field] += int(a[field] != b[field])
    print("independent executions", differences)
    assert not any(differences[c] for c in ("strict", "small", "intersection"))
    checks = {r["program"]: r for r in left}
    history = {r["program"]: r for r in table(PREFIX)}
    archive = {r["source"] for r in groups}
    assert all(
        checks[h][c] == history[h][c]
        for h in archive
        for c in ("strict", "small", "intersection")
    )
    r = read(RESULT / "pairs.json")
    assert (
        r["source"] == sha(RESULT / "design.json") and not r["counts"]["joint_changes"]
    )
    rows = compute(groups, checks)
    stats, cuts, steps = counts(rows)
    outputs = dict(observations=rows, contrasts=stats, slices=cuts, steps=steps)
    for k, values in outputs.items():
        write_csv(RESULT / (k + ".csv"), values)
    save(
        RESULT / "audit.json",
        dict(
            design=sha(RESULT / "design.json"),
            pairs=sha(RESULT / "pairs.json"),
            checks=[sha(RESULT / f"judgments{suf}.csv") for suf in ("", "-repeat")],
            distinct=len(checks),
            archive=len(archive),
            differences=differences,
            tests_per_pass=sum(
                len(q["small_status"]) + len(q["original_status"]) for q in left
            ),
            files={k: sha(RESULT / (k + ".csv")) for k in outputs},
            **{
                k: sum(r[k] for r in groups)
                for k in ("tokens", "joint_passes", "invalid", "truncated")
            },
        ),
    )
    for stat in stats:
        if stat["metric"] == "new":
            print(stat)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=6)
    args = ap.parse_args()
    assert not os.environ["CUDA_VISIBLE_DEVICES"]
    groups, programs = collect()
    print("rechecking", len(groups), "groups", flush=True)
    print(recheck()["counts"], flush=True)
    for repeat in (False, True):
        verify_answers(programs, args.workers, repeat)
    summarize(groups)
