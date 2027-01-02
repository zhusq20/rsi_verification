"""Align current comparisons, archived answers and fresh draws on the same visits."""

import argparse
from collections import defaultdict

from diagnostics import RESULTS, table, write_csv
from freeze import HERE
from partial_credit import DEST as COMPLETE
from resample import FRESH_MODES, SECOND_MODES, FRESH_STREAMS, STREAM
from second_report import DEST as SAMPLE, load_rows
from selection import read, save, sha

ROOT = RESULTS / "missing"
SPEC = HERE / "protocol/MISSING_zh.md"
BANK = RESULTS / "full-bank/audit.csv"
COHORT = RESULTS / "tracked/pilot/paths.csv"
MODES = (*FRESH_MODES, *SECOND_MODES)
SUBSETS = ("all", "screened", "risk", "literal", "copied", "no_good_history")


def key(r):
    return int(r["step"]), r["id"], int(r["show"])


def keep(r, label):
    return dict(
        all=True,
        screened=not r["risk"],
        risk=r["risk"],
        literal=r["literal"],
        copied=r["copied"],
        no_good_history=r["no_good_history"],
    )[label]


def cardinality(data):
    return dict(
        visits=len(data),
        prompts=len({(r["id"], r["show"]) for r in data}),
        tasks=len({r["id"] for r in data}),
    )


def current():
    assert sha(COHORT) == read(COHORT.parent / "report.json")["tables"]["paths.csv"]
    assert sha(BANK) == read(BANK.parent / "analysis.json")["outputs"]["audit.csv"]
    audit = read(COMPLETE / "audit.json")
    assert all(sha(COMPLETE / f) == h for f, h in audit["outputs"].items())
    stored = {(r["id"], int(r["show"])): r for r in table(BANK)}
    cohort = {r["id"]: r for r in table(COHORT)}
    original = {
        m: {
            key(r): r
            for r in table(
                RESULTS / ("fixed-A" if m == "A" else f"online-42-{m}") / "events.csv"
            )
        }
        for m in "ASRT"
    }
    assert len(stored) == 420 and len(cohort) == 400
    align = {
        (r["model"], *key(r)): int(r["aligned"])
        for r in table(COMPLETE / "measurements.csv")
        if r["source"] == "extra" and r["audit"] == "small"
    }
    for r in table(COMPLETE / "groups.csv"):
        m = r["model"]
        if m not in original:
            continue
        s, k, j = key(r)
        prior = original[m].pop((s, k, j))
        assert all(prior[f] == r[f] for f in ("direct", "covered"))
        h = stored.get((k, j))
        assert int(r["covered"]) == int(bool(h))
        any_diff = int(r["any_input"])
        passes = int(h["intersection"]) if h else 0
        best = int(h["best_intersection"]) if h else 0
        assert best >= passes
        copied = int(cohort[k]["confirmed"])
        yield dict(
            model=m,
            step=s,
            id=k,
            show=j,
            literal=int(r["direct"] == "4"),
            risk=int(r["flagged"]),
            copied=copied,
            no_good_history=int(copied and int(cohort[k]["intersection"]) == 0),
            split=any_diff,
            archive=int(bool(h)),
            program=h["program"] if h else "",
            pass_history=passes,
            best_history=best,
            positive=align.get((m, s, k, j), ""),
            remaining=(1 - any_diff) * (1 - passes),
        )
    assert not any(original.values())


def cross(data):
    out = []
    for m in "ASRT":
        for subset in SUBSETS:
            rows = [r for r in data if r["model"] == m and keep(r, subset)]
            filters = dict(
                all=lambda t: True,
                split=lambda t: t["split"],
                no_split=lambda t: not t["split"],
                split_history=lambda t: t["split"] and t["pass_history"],
                no_split_history=lambda t: not t["split"] and t["pass_history"],
                split_missing=lambda t: t["split"] and not t["pass_history"],
                remaining=lambda t: t["remaining"],
            )
            for label, fn in filters.items():
                part = [r for r in rows if fn(r)]
                out.append(
                    dict(
                        model=m,
                        subset=subset,
                        category=label,
                        **cardinality(part),
                        absent=sum(1 - r["archive"] for r in part),
                        failed=sum(r["archive"] - r["pass_history"] for r in part),
                        passing=sum(r["pass_history"] for r in part),
                        best=sum(r["best_history"] for r in part),
                        comparable=sum(r["positive"] != "" for r in part),
                        positive=sum(r["positive"] == 1 for r in part),
                        nonpositive_no_entry=sum(
                            r["positive"] == 0 and not r["pass_history"] for r in part
                        ),
                    )
                )
    return out


def frozen():
    data = list(current())
    out = cross(data)
    write_csv(ROOT / "current.csv", data, freeze=True)
    write_csv(ROOT / "cross.csv", out, freeze=True)
    save(
        ROOT / "current.json",
        dict(
            design=sha(SPEC),
            bank=sha(BANK),
            cohort=sha(COHORT),
            partial=sha(COMPLETE / "audit.json"),
            events=sha(ROOT / "current.csv"),
            summary=sha(ROOT / "cross.csv"),
        ),
        freeze=True,
    )
    for r in out:
        if r["subset"] == "all" and (r["model"] == "S" or r["category"] == "remaining"):
            print(
                *(
                    r[f]
                    for f in (
                        "model",
                        "category",
                        "visits",
                        "prompts",
                        "tasks",
                        "absent",
                        "failed",
                        "passing",
                        "best",
                        "positive",
                    )
                )
            )
    return {key(r): r for r in data if r["model"] == "S"}


def summaries(pairs, modes):
    out = []
    for subset in SUBSETS:
        for cat in (
            "all",
            "remaining",
            "no_split_history",
            "split_missing",
            "absent",
            "archive_fail",
        ):

            def in_scope(q):
                return (
                    keep(q, subset)
                    and dict(
                        all=True,
                        remaining=q["remaining"],
                        no_split_history=not q["split"] and q["pass_history"],
                        split_missing=q["split"] and not q["pass_history"],
                        absent=not q["archive"],
                        archive_fail=q["archive"] and not q["pass_history"],
                    )[cat]
                )

            group = [r for r in pairs if in_scope(r)]
            for m in modes:
                rs = [t for t in group if t["mode"] == m]
                if not rs:
                    continue
                for stream in [*sorted({z["stream"] for z in rs}), "combined"]:
                    a = [r for r in rs if stream == "combined" or stream == r["stream"]]
                    by = defaultdict(list)
                    for t in a:
                        by[key(t)].append(t)
                    assert set(len(vs) for vs in by.values()) == {len(a) // len(by)}
                    z = dict(
                        subset=subset,
                        category=cat,
                        mode=m,
                        stream=stream,
                        draws=4 * len(a),
                        units=len(a),
                        visits=len(by),
                        prompts=len({(k, v) for s, k, v in by}),
                        tasks=len({k for s, k, v in by}),
                    )
                    for name in (
                        "joint",
                        "intersection",
                        "any_small",
                        "all_checks",
                        "new",
                        "new_best",
                        "unsupported_new",
                        "strict",
                    ):
                        z[name] = sum(r[name] for r in a)
                        z[name + "_visits"] = sum(
                            any(t[name] for t in v) for v in by.values()
                        )
                        z[name + "_tasks"] = len({r["id"] for r in a if r[name]})
                    out.append(z)
    return out


def collect(part, events, repeat):
    which = {"base": ("base",), "fresh": ("fresh",), "all": ("fresh", "second")}[part]
    modes = (
        ("repeat", "omit")
        if part == "base"
        else FRESH_MODES
        if part == "fresh"
        else MODES
    )
    streams = (STREAM,) if part == "base" else FRESH_STREAMS
    pairs = {}
    for family in which:
        for r in load_rows(family, repeat):
            e = key(r)
            q = events[e]
            assert (
                r["covered"] == q["archive"] and int(r["direct"] == 4) == q["literal"]
            )
            if r["mode"] == "archive":
                if not repeat:
                    assert (
                        q["pass_history"] == r["intersection"]
                        and q["program"] == r["program"]
                    )
                continue
            z = dict(q)
            z.update(
                {
                    f: r[f]
                    for f in (
                        "stream",
                        "mode",
                        "joint",
                        "strict",
                        "intersection",
                        "all_checks",
                        "any_small",
                    )
                }
            )
            z["new"] = z["intersection"] * (1 - z["pass_history"])
            z["new_best"] = z["any_small"] * (1 - z["best_history"])
            z["unsupported_new"] = z["joint"] - z["intersection"]
            assert z["unsupported_new"] >= 0
            event = e, r["stream"], r["mode"]
            assert pairs.setdefault(event, z) == z
    assert set(pairs) == {(e, b, m) for e in events for b in streams for m in modes}
    return list(pairs.values()), modes


def all_draws(events, pairs):
    every = defaultdict(list)
    for r in pairs:
        every[key(r)].append(r)
    out = []
    for e, q in events.items():
        z = every[e]
        assert len(z) == 18
        exists = int(any(r["any_small"] for r in z))
        new = int(exists and not q["best_history"])
        gap = int(not (q["split"] or q["best_history"] or exists))
        out.append(dict(q, fresh_any=exists, new=new, missing_even_then=gap))
    return out


def main(part):
    data = frozen()
    if part == "current":
        return
    files = {}

    def write(title, records):
        path = ROOT / part / (title + ".csv")
        write_csv(path, records, freeze=True)
        files[path.name] = sha(path)

    for second in (False, True):
        suffix = "-repeat" if second else ""
        observations, modes = collect(part, data, second)
        summary = summaries(observations, modes)
        write("summary" + suffix, summary)
        if not second:
            write("joined", observations)
            for r in summary:
                if (
                    r["subset"] == "all"
                    and r["category"] == "remaining"
                    and r["stream"] == "combined"
                ):
                    print(
                        *(
                            r[f]
                            for f in (
                                "mode",
                                "visits",
                                "units",
                                "joint",
                                "intersection",
                                "any_small",
                                "any_small_visits",
                            )
                        )
                    )
        if part == "all":
            extreme = all_draws(data, observations)
            write("union" + suffix, extreme)
            bounds = []
            for group in SUBSETS:
                xs = [q for q in extreme if keep(q, group)]
                for field in (
                    "pass_history",
                    "split",
                    "remaining",
                    "best_history",
                    "fresh_any",
                    "new",
                    "missing_even_then",
                ):
                    sub = [q for q in xs if q[field]]
                    bounds.append(
                        dict(subset=group, metric=field, n=len(xs), **cardinality(sub))
                    )
            write("bounds" + suffix, bounds)
            if not second:
                for r in bounds:
                    if r["subset"] == "all":
                        print(r)
    studies = ["fresh", "second"] if part == "all" else [part]
    save(
        ROOT / part / "proof.json",
        dict(
            current=sha(ROOT / "current.json"),
            files=files,
            sources={
                g: {k: sha(SAMPLE / g / k) for k in ("check.json", "check-repeat.json")}
                for g in studies
            },
        ),
        freeze=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("part", choices=["current", "base", "fresh", "all"])
    args = p.parse_args()
    main(args.part)
