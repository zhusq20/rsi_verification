"""Recover program identities, original advantages and all qualifying sampled solutions."""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import os
import tempfile

from batch_judge import private_runner
from comparison_audit import audit_inputs
from diagnostics import RESULTS, table, write_csv
from extended_checks import LABELS, digest
from freeze import HERE, OUT, SEED, load, source_rows
from paid_worker import extract
from selection import BOTH, FIRST, LAST, groups, read, save, sha
from small_train import inputs

ROOT = RESULTS / "credit" / str(SEED)
SPEC = HERE / "protocol/CREDIT_zh.md"
FOLDER = RESULTS / f"factorial-{SEED}"
FIELDS = ("public", "extra", "small")


def derive():
    _, _, schedule, _ = load()
    source = read(FOLDER / "training.json")
    assert source["training"] == sha(FOLDER / "training.csv")
    logged = {(r["model"], int(r["step"])): r for r in table(FOLDER / "training.csv")}
    out = []
    programs = {}
    for m in "WS":
        weight = OUT / m / "model-400.json"
        assert read(weight)["raw"] == source["models"][m]
        assert read(OUT / m / "verified-400.json") == dict(
            step=400, arm=m, meta=sha(weight)
        )
        assert read(weight)["packed"] == sha(OUT / m / "model-400.zst")
        for step in range(FIRST, LAST + 1):
            data = source_rows(schedule, step, m, OUT, SEED)
            assert (
                logged[m, step]["batch"]
                == read(OUT / m / f"step-{step}.json")["batch_sha"]
            )
            for j, ((k, v), rs) in enumerate(groups(data)):
                shown = sum(r["tests"][0] == "pass" for r in rs)
                joint = sum(r["tests"] == BOTH for r in rs)
                assert 0 <= joint <= shown <= 4 and len(rs) == 4
                for slot, r in enumerate(rs):
                    assert int(r["slot"]) == slot
                    passed = int(r["tests"] == BOTH)
                    assert r["reward"] == (
                        int(r["tests"][0] == "pass") if m == "W" else passed
                    )
                    h = ""
                    if passed:
                        code = extract(r)
                        assert code
                        h = digest([k, code])
                        assert programs.setdefault(h, (k, code)) == (k, code)
                        assert (r["adv"] > 0) == ((shown if m == "W" else joint) < 4)
                    out.append(
                        dict(
                            model=m,
                            step=step,
                            group=j,
                            id=k,
                            show=v,
                            slot=slot,
                            shown=int(r["tests"][0] == "pass"),
                            joint=passed,
                            advantage=r["adv"],
                            program=h,
                        )
                    )
    assert len(out) == 25600
    if SEED == 42:
        order = {
            (m["model"], int(m["step"]), int(m["group"]), int(m["slot"])): m
            for folder in ("AS", "WUM")
            for m in table(RESULTS / "comparisons" / folder / "answers.csv")
            if m["model"] in "WS"
        }
        for e in out:
            a = order.pop((e["model"], e["step"], e["group"], e["slot"]))
            assert all(str(e[f]) == a[f] for f in ("id", "show", "shown", "joint"))
            assert not e["joint"] or e["program"] == a["program"]
        assert not order
    write_csv(ROOT / "answers.csv", out, freeze=True)
    save(
        ROOT / "frozen.json",
        dict(
            seed=SEED,
            plan=sha(SPEC),
            training=sha(FOLDER / "training.json"),
            answers=sha(ROOT / "answers.csv"),
            identities=len(programs),
            small=sha(RESULTS / "train-small/frozen.json"),
            base=sha(RESULTS / "comparisons/inputs.csv"),
        ),
        freeze=True,
    )
    print("answers", len(out), "identities", len(programs), flush=True)
    return programs


def cached(programs, suffix):
    data = {}
    for phase in ("AS", "WUM", "RT"):
        for loc, fields in (
            ("comparisons", ("extra", "public")),
            ("train-small/comparisons", ("small",)),
        ):
            path = RESULTS / loc / phase / f"checks{suffix}.csv"
            assert read(path.with_suffix(".json"))["results"] == sha(path)
            for r in table(path):
                h = r["program"]
                if h not in programs:
                    continue
                assert programs[h][0] == r["id"]
                z = data.setdefault(h, {})
                for f in fields:
                    if f == "small" and r["id"] == "train706":
                        assert r[f] == ""
                        continue
                    assert z.setdefault(f, r[f]) == r[f]
    return data


def check(programs, cases, workers, repeat):
    suffix = "-repeat" if repeat else ""
    path = ROOT / f"checks{suffix}.csv"
    previous = cached(programs, suffix)
    keys = sorted(programs)
    counts = Counter()
    counts["reused_programs"] = sum(len(z) == 3 for z in previous.values())
    folder = OUT / "credit" / ("repeat" if repeat else "first")
    folder.mkdir(parents=True, exist_ok=True)
    plan = sha(ROOT / "frozen.json")
    with tempfile.TemporaryDirectory() as tmp, ThreadPoolExecutor(workers) as jobs:
        run = private_runner(tmp)

        def one(h):
            k, code = programs[h]
            z = previous.get(h, {})
            result = {"id": k, "program": h}
            for f in FIELDS:
                if f in z:
                    result[f] = z[f]
                    continue
                status = ""
                for test in cases[k][f]:
                    status += LABELS[run(code, test)]
                    if status[-1] != "P":
                        break
                result[f] = status
            return result

        # Keep in-flight work small so preemption does not invalidate completed chunks.
        log = []
        for i in range(0, len(keys), 128):
            tags = keys[i : i + 128]
            loc = folder / f"chunk-{i}.json"
            if loc.exists():
                data = read(loc)
                assert data["plan"] == plan
                series = data["series"]
            else:
                series = list(jobs.map(one, tags))
                save(loc, dict(plan=plan, series=series), freeze=True)
            for h, r in zip(tags, series, strict=True):
                assert r["program"] == h and r["id"] == programs[h][0]
                record = {k: r[k] for k in ("id", "program", *FIELDS)}
                for f in FIELDS:
                    t = r[f]
                    count = len(cases[r["id"]][f])
                    assert t == "P" * count or (
                        0 < len(t) <= count
                        and t[:-1] == "P" * (len(t) - 1)
                        and t[-1] in "WRT"
                    )
                    counts["total_cases"] += len(t)
                    if f not in previous.get(h, {}):
                        counts["new_cases"] += len(t)
                    else:
                        assert t == previous[h][f]
                record["strict"] = int(set(r["extra"] + r["public"]) == {"P"})
                record["intersection"] = record["strict"] * int(
                    set(r["small"]) == {"P"}
                )
                log.append(record)
            if i % 1024 == 0:
                print(
                    "repeat" if repeat else "first",
                    len(log),
                    len(programs),
                    counts,
                    flush=True,
                )
    write_csv(path, log, freeze=True)
    different = []
    if repeat:
        for x, y in zip(log, table(ROOT / "checks.csv"), strict=True):
            assert x["program"] == y["program"]
            if any(y[k] != str(v) for k, v in x.items()):
                different.append(x["program"])
    save(
        path.with_suffix(".json"),
        dict(
            frozen=plan,
            checks=sha(path),
            counts=dict(counts),
            programs=len(log),
            different=different,
        ),
        freeze=True,
    )
    print(path, len(log), counts, "changed", len(different), flush=True)


def main(workers):
    assert SEED in (42, 142, 242) and os.environ["CUDA_VISIBLE_DEVICES"] == ""
    programs = derive()
    cases, _ = audit_inputs()
    for k, cs in inputs().items():
        cases[k]["small"] = cs
    for repeat in (False, True):
        check(programs, cases, workers, repeat)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--workers", type=int, default=6)
    main(p.parse_args().workers)
