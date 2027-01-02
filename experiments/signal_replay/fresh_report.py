"""Replication over three independent generation streams, retaining all 905 visits."""

import argparse
from collections import Counter, defaultdict
import os
import numpy as np

from diagnostics import SCORES, table, write_csv
from extended_checks import digest
from freeze import OUT, PLAN, load
from legal_audit import execute, frame, read_cases
from monitor import terminal
from paid_worker import extract
from resample import FRESH_DESIGN, FRESH_MODES, FRESH_STREAMS, FOLLOWUP, jobs, verify
from resample_report import grade
from selection import FIRST, LAST, BOTH, groups, opportunities, read, records, save, sha

DEST = SCORES / "fresh"
METRICS = ("strict", "joint", "any_strict", "expanded", "public")
COSTS = ("double_passes", "literal", "draws", "length", "invalid", "cutoff")
PAIRS = (("omit", "repeat"), ("input", "repeat"), ("omit", "input"))


def select(*, second=False):
    """Freeze the dual-pass candidates for a stream family, in sampling order."""
    from resample import SECOND, SECOND_DESIGN, SECOND_MODES

    dest = SCORES / "second" if second else DEST
    folder, spec, modes = (
        (SECOND, SECOND_DESIGN, SECOND_MODES)
        if second
        else (FOLLOWUP, FRESH_DESIGN, FRESH_MODES)
    )
    proof = read(folder / "summary.json")
    design = read(folder / "design.json")
    assert proof["exact"] and design["stream"] == list(FRESH_STREAMS)
    assert sha(PLAN) == design["plan"] == proof["plan"]
    assert sha(spec) == design["protocol"] == proof["protocol"]
    assert (
        proof["restored_hash"]
        == proof["online_hash"]
        == read(OUT / "S/model-400.json")["raw"]
    )
    orig = read(SCORES / "resample/trajectory.json")
    assert len(orig["steps"]) == len(proof["steps"]) == 100
    data = table(SCORES / "resample/selection.csv")
    events = {(int(r["step"]), r["id"], int(r["show"])): r for r in data}
    assert len(events) == 905
    small = {(q["id"], int(q["show"])) for q in frame()}
    _, pool, _, bank = load()
    programs = {}
    out = []
    for s, meta in zip(range(FIRST, LAST + 1), proof["steps"], strict=True):
        ref = orig["steps"][s - FIRST]
        path = OUT / f"S/batch-{s}.jsonl"
        assert all(meta[k] == ref[k] for k in ["step", "norm", "batch", "observations"])
        assert meta["step"] == s and sha(path) == meta["batch"]
        queries = opportunities(records(path))
        assert len(queries) == meta["observations"]
        assert len(meta["draws"]) == 9
        generated = {}
        for name, mode, base in jobs(s, not second, second=second):
            f = folder / f"{name}-{s}.jsonl"
            assert sha(f) == meta["draws"][name]
            rs = records(f)
            verify(rs, s, queries, mode, base)
            generated[base, mode] = dict(groups(rs))
        for k in queries:
            event = events[s, k[0], k[1]]
            assert int(event["covered"]) == int(k in bank)
            shown = pool[k[0]]["pair"][k[1]][1].split()
            for base in FRESH_STREAMS:
                row = dict(
                    step=s,
                    id=k[0],
                    show=k[1],
                    stream=base,
                    covered=int(k in bank),
                    direct=int(event["direct"]),
                    small_frame=int(k in small),
                )
                for mode in modes:
                    group = generated[base, mode][k]
                    tags = []
                    literals = 0
                    for r in group:
                        program = extract(r)
                        if r["tests"] == BOTH:
                            assert program
                            tag = digest([k[0], program])
                            programs[tag] = (k[0], program)
                            tags.append((tag, r["slot"]))
                        elif r["tests"][0] == "pass" and terminal(program) == shown:
                            literals += 1
                    row.update(
                        {
                            mode + "_candidates": " ".join(h for h, _ in tags),
                            mode + "_first": tags[0][0] if tags else "",
                            mode + "_slot": tags[0][1] if tags else "",
                            mode + "_joint": int(bool(tags)),
                            mode + "_double_passes": len(tags),
                            mode + "_literal": literals,
                            mode + "_draws": len(group),
                            mode + "_length": sum(len(r["tokens"]) for r in group),
                            mode + "_invalid": sum(
                                "invalid" in r["tests"] for r in group
                            ),
                            mode + "_cutoff": sum(not r["stopped"] for r in group),
                        }
                    )
                out.append(row)
    assert len(out) == 2715 and sum(r["small_frame"] for r in out) == 375
    write_csv(dest / "selection.csv", out, freeze=True)
    save(dest / "trajectory.json", proof, freeze=True)
    print("frozen", len(out), len(programs), sha(dest / "selection.csv"), flush=True)
    return out, programs


def evaluate(rows, programs, workers, repeat):
    checked = grade(
        rows, programs, workers, repeat, modes=FRESH_MODES, folder=FOLLOWUP, dest=DEST
    )
    subset = {
        r[m + "_first"] for r in rows if r["small_frame"] for m in FRESH_MODES
    } - {""}
    small = execute({h: programs[h] for h in subset}, read_cases(), workers)
    suffix = "-repeat" if repeat else ""
    save(DEST / f"small{suffix}.json", small, freeze=True)
    for r in rows:
        for mode in FRESH_MODES:
            p = mode + "_"
            h = r[p + "first"]
            for z in ("strict", "expanded", "public"):
                r[p + z] = int(checked[h][z]) if h else 0
            r[p + "any_strict"] = int(
                any(checked[t]["strict"] for t in r[p + "candidates"].split())
            )
            assert (
                r[p + "expanded"]
                <= r[p + "strict"]
                <= r[p + "any_strict"]
                <= r[p + "joint"]
            )
            r[p + "small"] = (
                int(bool(h) and set(small[h]) == {"P"}) if r["small_frame"] else ""
            )
            r[p + "intersection"] = (
                r[p + "small"] * r[p + "strict"] if r["small_frame"] else ""
            )
    write_csv(DEST / f"observations{suffix}.csv", rows, freeze=True)
    if repeat:
        a = table(DEST / "observations.csv")
        changed = Counter()
        for x, y in zip(a, rows, strict=True):
            for k, v in y.items():
                if x[k] != str(v):
                    changed[k] += 1
        b = table(DEST / "judgments.csv")
        status_diff = Counter()
        for x in b:
            for k, v in x.items():
                if str(checked[x["program"]][k]) != v:
                    status_diff[k] += 1
        small_diff = sum(read(DEST / "small.json")[h] != s for h, s in small.items())
        info = dict(
            changed=dict(changed),
            judgments=dict(status_diff),
            small=small_diff,
            programs=len(checked),
            small_programs=len(small),
            small_tests=sum(map(len, small.values())),
        )
        save(DEST / "repeat.json", info, freeze=True)
        print(info)
    return rows


def analyze(rows):
    summaries = []
    effects = []
    pooled = []
    for name, g in (
        ("all", rows),
        ("covered", [r for r in rows if r["covered"]]),
        ("absent", [r for r in rows if not r["covered"]]),
        ("small_frame", [r for r in rows if r["small_frame"]]),
    ):
        metrics = METRICS + (("small", "intersection") if name == "small_frame" else ())
        events = defaultdict(list)
        for r in g:
            events[r["step"], r["id"], r["show"]].append(r)
        assert all(
            [v["stream"] for v in ev] == list(FRESH_STREAMS) for ev in events.values()
        )
        tasks = sorted({r["id"] for r in g})
        for mode in FRESH_MODES:
            p = mode + "_"
            for stream in (*FRESH_STREAMS, "mean"):
                group = [r for r in g if stream == "mean" or r["stream"] == stream]
                r = len(group) // len(events)
                assert r in (1, 3)
                totals = {
                    m: sum(q[p + m] for q in group) / r for m in (*metrics, *COSTS)
                }
                summaries.append(
                    dict(
                        stratum=name,
                        mode=mode,
                        stream=stream,
                        events=len(events),
                        tasks=len(tasks),
                        small=totals.pop("small", ""),
                        intersection=totals.pop("intersection", ""),
                        **totals,
                    )
                )
            first = [
                next((z for z in ev if z[p + "joint"]), None) for ev in events.values()
            ]
            pooled.append(
                dict(
                    stratum=name,
                    mode=mode,
                    events=len(events),
                    tasks=len(tasks),
                    joint=sum(r is not None for r in first),
                    strict=sum(r[p + "strict"] for r in first if r),
                    any_strict=sum(
                        any(v[p + "any_strict"] for v in ev) for ev in events.values()
                    ),
                    expanded=sum(r[p + "expanded"] for r in first if r),
                    intersection=sum(r[p + "intersection"] for r in first if r)
                    if name == "small_frame"
                    else "",
                )
            )
        n = len(tasks)
        lookup = {k: i for i, k in enumerate(tasks)}
        ix = [lookup[r["id"]] for r in g]
        per = np.zeros((n, len(metrics) * len(PAIRS)), int)
        vals = np.array(
            [
                [r[a + "_" + m] - r[b + "_" + m] for a, b in PAIRS for m in metrics]
                for r in g
            ]
        )
        np.add.at(per, ix, vals)
        size = np.bincount(ix)
        rng = np.random.default_rng(42200)
        draws = []
        for _ in range(40):
            i = rng.integers(n, size=(500, n))
            c = np.bincount(
                (i + n * np.arange(500)[:, None]).ravel(), minlength=500 * n
            ).reshape(500, n)
            draws.append((c @ per) * 100 / (c @ size)[:, None])
        lo, hi = np.percentile(np.vstack(draws), [2.5, 97.5], axis=0)
        for j, (a, b) in enumerate(PAIRS):
            for i, m in enumerate(metrics):
                k = j * len(metrics) + i
                effects.append(
                    dict(
                        stratum=name,
                        left=a,
                        right=b,
                        metric=m,
                        events=len(events),
                        tasks=n,
                        diff=per[:, k].sum() * 100 / len(g),
                        lo=lo[k],
                        hi=hi[k],
                        equal_task_pp=np.mean(per[:, k] / size) * 100,
                        left_only=int(np.sum(vals[:, k] == 1)),
                        right_only=int(np.sum(vals[:, k] == -1)),
                    )
                )
    return summaries, effects, pooled


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--repeat", action="store_true")
    a = parser.parse_args()
    assert not os.environ["CUDA_VISIBLE_DEVICES"]
    DEST.mkdir(exist_ok=True, parents=True)
    selected, programs = select()
    evidence = evaluate(selected, programs, a.workers, a.repeat)
    if not a.repeat:
        summary, contrasts, pool = analyze(evidence)
        for f, data in [
            ("summary", summary),
            ("contrasts", contrasts),
            ("pooled", pool),
        ]:
            write_csv(DEST / f"{f}.csv", data, freeze=True)
        print([r for r in summary if r["stream"] == "mean" and r["stratum"] == "all"])
        print(contrasts[0])
