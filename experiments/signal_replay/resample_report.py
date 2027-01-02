"""Score the two locked response streams after the strict-only trajectory has been checked."""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import os
import tempfile

import numpy as np

from batch_judge import private_runner
from diagnostics import RESULTS, table, write_csv
from extended_checks import additional, digest, LABELS
from freeze import OUT, PLAN, SEED, load
from monitor import terminal
from paid_worker import extract
from resample import DESIGN, FOLDER, MODES, verify
from selection import BOTH, FIRST, LAST, groups, opportunities, read, records, save, sha

DEST = RESULTS / f"pilot-{SEED}" / "resample"
METRICS = ("strict", "joint", "any_strict", "expanded", "public")


def collect():
    proof = read(FOLDER / "summary.json")
    assert (
        proof["plan"] == sha(PLAN)
        and proof["protocol"] == sha(DESIGN)
        and proof["exact"]
    )
    assert (
        proof["restored_hash"]
        == proof["online_hash"]
        == read(OUT / f"S/model-{LAST}.json")["raw"]
    )
    assert len(proof["steps"]) == 100 and SEED == 42
    _, pool, _, bank = load()
    events = table(RESULTS / f"online-{SEED}-S/events.csv")
    by = {(int(r["step"]), r["id"], int(r["show"])): r for r in events}
    assert len(by) == len(events) == 905
    out = []
    programs = {}
    for s, summary in enumerate(proof["steps"], start=FIRST):
        path = OUT / f"S/batch-{s}.jsonl"
        assert sha(path) == summary["batch"] and s == summary["step"]
        assert read(OUT / f"S/step-{s}.json")["update"]["norm"] == summary["norm"]
        queries = opportunities(records(path))
        assert len(queries) == summary["observations"]
        generated = {}
        for mode in MODES:
            f = FOLDER / f"{mode}-{s}.jsonl"
            assert sha(f) == summary["draws"][mode]
            rs = records(f)
            verify(rs, s, queries, mode)
            generated[mode] = dict(groups(rs))
        for k in queries:
            raw = by[s, k[0], k[1]]
            assert int(raw["covered"]) == int(k in bank)
            r = {j: int(x) if j != "id" else x for j, x in raw.items()}
            output = pool[k[0]]["pair"][k[1]][1].split()
            for mode in (*MODES, "archive"):
                g = (
                    generated[mode][k]
                    if mode in MODES
                    else [bank[k]]
                    if k in bank
                    else []
                )
                hits = []
                literals = 0
                for sample in g:
                    program = extract(sample)
                    if sample["tests"] == BOTH:
                        assert program
                        tag = digest([k[0], program])
                        programs[tag] = (k[0], program)
                        hits.append((sample["slot"], tag))
                    if (
                        sample["tests"][0] == "pass"
                        and sample["tests"] != BOTH
                        and terminal(program) == output
                    ):
                        literals += 1
                r.update(
                    {
                        mode + "_candidates": " ".join(h for _, h in hits),
                        mode + "_first": hits[0][1] if hits else "",
                        mode + "_slot": hits[0][0] if hits else "",
                        mode + "_joint": int(bool(hits)),
                        mode + "_double_passes": len(hits),
                        mode + "_draws": len(g),
                        mode + "_literal": literals,
                        mode + "_length": sum(len(x["tokens"]) for x in g),
                        mode + "_cutoff": sum(not x["stopped"] for x in g),
                        mode + "_invalid": sum("invalid" in x["tests"] for x in g),
                    }
                )
            out.append(r)
    assert len(out) == 905 and sum(r["archive_joint"] for r in out) == 127
    write_csv(DEST / "selection.csv", out, freeze=True)
    save(DEST / "trajectory.json", proof, freeze=True)
    return out, programs


def grade(
    selected,
    programs,
    workers,
    repeat,
    *,
    modes=(*MODES, "archive"),
    folder=FOLDER,
    dest=DEST,
):
    from codecontests_source import panels

    audit = {k: q for k, (which, q) in panels().items() if which == "training"}
    add = additional()
    assert not any(add[k]["private"] for k in audit)
    first = {r[m + "_first"] for r in selected for m in modes} - {""}
    saved = folder / ("grades-repeat" if repeat else "grades")
    saved.mkdir(exist_ok=True)
    checked = {}
    with tempfile.TemporaryDirectory() as tmp, ThreadPoolExecutor(workers) as executor:
        check = private_runner(tmp)

        def one(tag):
            k, program = programs[tag]
            cases = audit[k]["examples"] + audit[k]["hidden"]
            results = "".join(LABELS[check(program, test)] for test in cases)
            strict = int(set(results) == {"P"})
            extra = ""
            if tag in first and strict:
                for test in add[k]["generated"]:
                    extra += LABELS[check(program, test)]
                    if extra[-1] != "P":
                        break
            return dict(
                program=tag,
                id=k,
                tests=results,
                strict=strict,
                public=int(set(results[:-10]) == {"P"}),
                generated_status=extra,
                generated_n=len(add[k]["generated"]),
                expanded=int(strict and extra == "P" * len(add[k]["generated"]))
                if tag in first
                else "",
            )

        keys = sorted(programs)
        pending = {}
        for j in range(0, len(keys), 50):
            if not (saved / f"batch-{j}.json").exists():
                for k in keys[j : j + 50]:
                    pending[k] = executor.submit(one, k)
        for j in range(0, len(keys), 50):
            p = saved / f"batch-{j}.json"
            part = keys[j : j + 50]
            if not p.exists():
                save(p, [pending[k].result() for k in part], freeze=True)
            rows = read(p)
            assert [r["program"] for r in rows] == part
            checked.update({r["program"]: r for r in rows})
            print("checked", len(checked), "/", len(keys), flush=True)
    output = dest / ("judgments-repeat.csv" if repeat else "judgments.csv")
    write_csv(output, list(checked.values()))
    return checked


def combine(rows, checked):
    quality = {
        (q["id"], int(q["show"])): int(q["strict"]) for q in table(RESULTS / "bank.csv")
    }
    for r in rows:
        for mode in (*MODES, "archive"):
            k = mode + "_"
            best = r[k + "first"]
            for name in ("strict", "expanded", "public"):
                r[k + name] = int(checked[best][name]) if best else 0
            r[k + "any_strict"] = int(
                any(checked[h]["strict"] for h in r[k + "candidates"].split())
            )
            assert (
                r[k + "expanded"]
                <= r[k + "strict"]
                <= r[k + "any_strict"]
                <= r[k + "joint"]
            )
        r["archive_disagreement"] = int(
            r["archive_strict"] != quality.get((r["id"], r["show"]), 0)
        )
    return rows


def compare(rows, ident):
    tasks = sorted({r["id"] for r in rows})
    by = defaultdict(list)
    for r in rows:
        by[r["id"]].append([r["omit_" + m] - r["repeat_" + m] for m in METRICS])
    diff = np.array([np.sum(by[k], axis=0) for k in tasks])
    size = np.array([len(by[k]) for k in tasks])
    n = len(tasks)
    rng = np.random.default_rng(42200)
    draws = []
    for _ in range(40):
        ix = rng.integers(n, size=(500, n))
        draws.append(diff[ix].sum(1) * 100 / size[ix].sum(1)[:, None])
    lo, hi = np.percentile(np.vstack(draws), [2.5, 97.5], axis=0)
    result = []
    for j, metric in enumerate(METRICS):
        changes = Counter(r["omit_" + metric] - r["repeat_" + metric] for r in rows)
        result.append(
            dict(
                stratum=ident,
                metric=metric,
                events=len(rows),
                tasks=n,
                diff_pp=diff[:, j].sum() * 100 / len(rows),
                lo=lo[j],
                hi=hi[j],
                omit_only=changes[1],
                repeat_only=changes[-1],
                equal_task_pp=np.mean(diff[:, j] / size) * 100,
            )
        )
    return result


def summarize(rows):
    totals = []
    contrasts = []
    for name, g in [
        ("all", rows),
        ("covered", [r for r in rows if r["covered"]]),
        ("absent", [r for r in rows if not r["covered"]]),
        ("all_literal", [r for r in rows if r["direct"] == 4]),
        ("other", [r for r in rows if r["direct"] < 4]),
    ]:
        for mode in ("archive", *MODES):
            totals.append(
                dict(
                    stratum=name,
                    mode=mode,
                    events=len(g),
                    tasks=len({x["id"] for x in g}),
                    **{
                        metric: sum(r[mode + "_" + metric] for r in g)
                        for metric in (
                            *METRICS,
                            "draws",
                            "double_passes",
                            "literal",
                            "length",
                            "cutoff",
                            "invalid",
                        )
                    },
                )
            )
        contrasts.extend(compare(g, name))
    write_csv(DEST / "summary.csv", totals)
    write_csv(DEST / "contrasts.csv", contrasts)
    print(totals[:3], contrasts[0])


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--repeat", action="store_true")
    a = p.parse_args()
    assert os.environ["CUDA_VISIBLE_DEVICES"] == ""
    DEST.mkdir(exist_ok=True, parents=True)
    selected, programs = collect()
    print(
        "first candidate selection frozen",
        len(programs),
        sha(DEST / "selection.csv"),
        flush=True,
    )
    grades = grade(selected, programs, a.workers, a.repeat)
    rows = combine(selected, grades)
    if a.repeat:
        saved = table(DEST / "observations.csv")
        diff = Counter()
        for x, y in zip(saved, rows, strict=True):
            for k in y:
                if str(y[k]) != x[k]:
                    diff[k] += 1
        save(DEST / "recheck.json", dict(events=len(rows), changed=dict(diff)))
        print("recheck", diff)
    else:
        write_csv(DEST / "observations.csv", rows)
        summarize(rows)
    print("archive disagreements", sum(r["archive_disagreement"] for r in rows))
