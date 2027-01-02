"""Apply a locked set of development stress tests, keeping every eligible program."""

import argparse
from collections import Counter
import os

from diagnostics import table, write_csv
from execution import audit_subset
from extended_checks import digest, folders, LABELS
from freeze import OUT, SEED
from paid_worker import extract
from panel_roster import DEST, EXPECTED, PANELS
from panel_scale import prepare
from selection import read, records, save, sha


def materialize(root, panel, modes):
    assert not os.environ["CUDA_VISIBLE_DEVICES"]
    plan = read(root / "audit-plan.json")
    assert plan["frame"] == sha(root / "frame.json")
    assert read(root / "frame.json")["roster"] == sha(root / "selected.csv")
    frame = {
        (r["model"], int(r["seed"]), r["id"]): r for r in table(root / "selected.csv")
    }
    programs = {}
    for mode in modes:
        for label, m, seed, folder in folders(mode):
            # Do not open predictions for the other panel.
            if label != panel:
                continue
            meta = read(folder / "summary.json")
            for i in range(8 if panel == "original" else 4):
                part = folder / f"part-{i}.jsonl"
                assert sha(part) == meta["files"][part.name]
                for r in records(part):
                    if panel == "original" and not r["id"].endswith("-full"):
                        continue
                    k = r["id"].removesuffix("-full")
                    row = frame.pop((m, seed, k))
                    assert int(row["strict"]) == int(r["T"])
                    if int(row["previous"]):
                        h = row["program"]
                        source = extract(r)
                        assert source and digest([k, source]) == h
                        assert programs.setdefault(h, (k, source)) == (k, source)
    assert not frame
    return programs


def execute(root, log, programs, tests, workers):
    assert {k for k, _ in programs.values()} == set(tests)
    spec = digest(tests)
    print(
        "Executing",
        len(programs),
        "identities",
        sum(len(tests[k]) for k, _ in programs.values()),
        "runs per round",
        flush=True,
    )

    def run(judge, k, code):
        return dict(status="".join(LABELS[judge(code, (x, y))] for _, x, y in tests[k]))

    scores = []
    for repeat in (False, True):
        records_ = audit_subset(
            root, log, "checks", programs, spec, run, workers, repeat
        )
        assert len(records_) == len(programs)
        scores.append({r["program"]: r["status"] for r in records_})
    rows = []
    for h, (k, _) in sorted(programs.items()):
        a, b = (v[h] for v in scores)
        assert len(a) == len(b) == len(tests[k]) and set(a + b) <= set("PWRT")
        rows.append(
            dict(
                id=k,
                program=h,
                tests=len(a),
                first=a,
                repeat=b,
                changed=int(a != b),
                passed=int(set(a) <= {"P"}),
                both=int(set(a + b) <= {"P"}),
                relaxed=int("W" not in a),
                wrong=int("W" in a),
                timeout=int("T" in a),
                runtime=int("R" in a),
            )
        )
    write_csv(root / "grades.csv", rows, freeze=True)
    save(
        root / "verified.json",
        dict(
            plan=sha(root / "audit-plan.json"),
            spec=spec,
            outputs={
                f: sha(root / f)
                for f in ("checks.csv", "checks-repeat.csv", "grades.csv")
            },
            programs=len(programs),
            trials=sum(r["tests"] for r in rows),
            changes=sum(r["changed"] for r in rows),
        ),
        freeze=True,
    )
    print(
        "Outcomes",
        Counter((r["passed"], r["both"], r["changed"]) for r in rows),
        flush=True,
    )


def check(panel, workers):
    assert SEED == 42
    root = DEST / panel
    tests = prepare(panel, "verify", workers)
    programs = materialize(root, panel, ["early", "pilot", "controls-" + panel])
    assert len(programs) == EXPECTED[panel][1]
    execute(root, OUT / "panel-scale" / panel, programs, tests, workers)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("panel", choices=PANELS)
    p.add_argument("--workers", type=int, default=8)
    args = p.parse_args()
    check(args.panel, args.workers)
