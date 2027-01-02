"""Audit ranking on new inputs for the entire non-exhausted training panel."""

import argparse
import os
from collections import Counter
from comparison_audit import (
    DEST as LOGS,
    STUDIES,
    audit_inputs,
    check,
    roster,
    status_file,
)
from comparison_report import group_rows, aggregate
from diagnostics import RESULTS, table, write_csv
from extended_checks import digest
from freeze import HERE, OUT
from small_train import DEST, DESIGN, inputs
from selection import read, save, sha
from upstream_cases import test_input

SENSITIVITY = HERE / "protocol/TRAIN_SCREEN_zh.md"
ROOT = DEST / "comparisons"
CACHE = OUT / "train-small/comparisons"
TESTS = ("small",)


def screen():
    reasons = {}
    for row in table(RESULTS / "validity/source.csv"):
        if row["panel"] != "training" or not int(row["flag"]):
            continue
        if int(row["malformed"]):
            r = "grid"
        elif int(row["multiple"]):
            r = "multiple"
        elif int(row["numeric"]):
            r = "tolerance"
        else:
            raise AssertionError
        reasons[row["id"]] = r
    assert len(reasons) == 9
    for r, ids in {
        "grid": [33, 443, 1941, 2096, 2108],
        "placeholder": [2684, 4459],
        "fullwidth": [2772],
        "multiple": [2711, 4312],
        "statement": [761, 1421, 2443, 3484, 3596, 4286, 4412],
        "generated_domain": [706, 2406],
    }.items():
        for i in ids:
            k = "train" + str(i)
            assert k not in reasons
            reasons[k] = r
    assert len(reasons) == 28
    return reasons


def prepared():
    reasons = screen()
    cases = inputs()
    assert set(reasons) <= cases.keys()
    assert len(cases.pop("train706")) == 8
    assert len(cases) == 399 and sum(map(len, cases.values())) == 5813
    cases["train706"] = []
    series = {k: {"small": cases[k]} for k in sorted(cases, key=lambda t: int(t[5:]))}
    meta = [
        dict(
            id=k,
            small=len(g["small"]),
            flagged=int(k in reasons),
            reason=reasons.get(k, ""),
        )
        for k, g in series.items()
    ]
    write_csv(ROOT / "inputs.csv", meta, freeze=True)
    key = digest(
        [sha(DEST / "frozen.json"), sha(ROOT / "inputs.csv"), sha(SENSITIVITY)]
    )
    return series, key


def check_study(study, workers, mode):
    data, key = prepared()
    old, prompts = audit_inputs()
    assert all(
        k in data
        and (
            k == "train706"
            or not g["constructed"]
            or g["constructed"] == data[k]["small"]
        )
        for k, g in old.items()
    )
    for k, g in old.items():
        known = {test_input(x) for x, y in g["extra"] + g["public"]}
        assert not known.intersection(test_input(x) for x, y in data[k]["small"])
    programs = roster(study, prompts, digest(old))
    src = LOGS / study
    save(
        ROOT / study / "selection.json",
        dict(
            plan=sha(DESIGN),
            sensitivity=sha(SENSITIVITY),
            inputs=key,
            source=sha(src / "selection.json"),
            roster=sha(src / "answers.csv"),
            programs=len(programs),
            tasks=399,
        ),
        freeze=True,
    )
    for repeat in [False, True] if mode == "both" else [mode == "repeat"]:
        check(
            study,
            programs,
            data,
            key,
            repeat,
            workers,
            root=ROOT,
            cache_root=CACHE,
            tests=TESTS,
        )


def grade_table(study, repeat=False):
    src = LOGS / study
    p = ROOT / study
    manifest = read(p / "selection.json")
    assert manifest["plan"] == sha(DESIGN) and manifest["sensitivity"] == sha(
        SENSITIVITY
    )
    assert manifest["source"] == sha(src / "selection.json") and manifest[
        "roster"
    ] == sha(src / "answers.csv")
    assert manifest["inputs"] == prepared()[1]
    checked = {}
    for root in [ROOT, LOGS]:
        path = status_file(study, repeat, root)
        assert sha(path) == read(path.with_suffix(".json"))["results"]
        checked[root] = {r["program"]: r for r in table(path)}
    programs = checked[ROOT]
    assert (
        len(programs) == manifest["programs"]
        and programs.keys() == checked[LOGS].keys()
    )
    cases = {r["id"]: r for r in table(ROOT / "inputs.csv")}
    for k, r in cases.items():
        r["small_extra"] = int(r["small"]) + 10 if int(r["small"]) else 0
    for h, r in programs.items():
        other = checked[LOGS][h]
        assert r["id"] == other["id"]
        if other["constructed"]:
            assert r["small"] == other["constructed"] or (set(r["small"]) == {"P"}) == (
                set(other["constructed"]) == {"P"}
            )
        r["small_extra"] = r["small"] + other["extra"]
    data = table(src / "answers.csv")
    rows = group_rows(study, data, programs, cases, ["small", "small_extra"])
    return rows


def report(study):
    out = ROOT / study
    before = None
    for repeat in [False, True]:
        rows = grade_table(study, repeat)
        totals, contrasts = aggregate(rows)
        tag = "-repeat" if repeat else ""
        write_csv(out / f"summary{tag}.csv", totals, freeze=True)
        write_csv(out / f"contrasts{tag}.csv", contrasts, freeze=True)
        if repeat:
            assert len(rows) == len(before)
            changed = [
                (r["model"], r["step"], r["group"], r["audit"])
                for r, q in zip(rows, before)
                if r != q
            ]
            print("Changed groups", len(changed), changed[:10])
            save(out / "changes.json", dict(changed=changed), freeze=True)
            break
        before = rows
        write_csv(out / "groups.csv", rows, freeze=True)
        for r in totals:
            if (
                r["audit"] != "small"
                or r["subset"] != "all"
                or r["kind"] not in ["gained", "lost", "tie_rejected"]
            ):
                continue
            t = "joint" if r["kind"] == "gained" else "shown"
            print(
                r["model"],
                r["kind"],
                r["n"],
                r["any_pass"],
                [
                    r[f"{t}_{m}"]
                    for m in (
                        "aligned",
                        "neutral",
                        "opposite",
                        "preferred",
                        "preferred_pass",
                    )
                ],
            )
        for r in contrasts:
            if r["kind"] == "all":
                print(
                    r["model"],
                    r["audit"],
                    r["subset"],
                    r["groups"],
                    r["questions"],
                    *[round(r[m], 5) for m in ("diff", "lo", "hi")],
                )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("action", choices=["check", "report", "verify"])
    ap.add_argument("study", nargs="?", choices=STUDIES)
    ap.add_argument("--mode", choices=["check", "repeat", "both"], default="both")
    ap.add_argument("--workers", type=int, default=7)
    args = ap.parse_args()
    assert not os.environ["CUDA_VISIBLE_DEVICES"] and 1 <= args.workers <= 12
    if args.action == "verify":
        print(prepared()[1], Counter(screen().values()))
    elif args.action == "check":
        assert args.study
        check_study(args.study, args.workers, args.mode)
    else:
        assert args.study
        report(args.study)
