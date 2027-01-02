"""Recheck the entire eligible set of stored and greedy outputs at two budgets."""

import argparse
from pathlib import Path

import batch_judge
import sandbox
from budget_runner import LIMITS, run
from diagnostics import table, write_csv
from freeze import HERE
from recovery_check import materialize
from recovery_scale import DEST, prepare, control_code
from selection import sha, read, save

OUT = DEST / "budget"
DESIGN = HERE / "protocol/RESOURCE_zh.md"


def lock():
    verified = read(DEST / "verified.json")
    assert verified["outputs"]["grades"] == sha(DEST / "grades.csv")
    assert sha(DEST / "selected.csv") == read(DEST / "frame.json")["selected"]
    keep = [
        r
        for r in table(DEST / "selected.csv")
        if r["period"] == "first" or r["period"].startswith("greedy_")
    ]
    keys = {r["program"]: r["id"] for r in keep}
    assert (len(keep), len(keys), len(set(keys.values()))) == (90, 63, 13)
    original = Path(sandbox.__file__)
    scripts = [Path(__file__), HERE / "budget_runner.py"]
    external = [original, original.with_name("isolated.py"), Path(batch_judge.__file__)]
    write_csv(OUT / "roster.csv", keep, freeze=True)
    save(
        OUT / "plan.json",
        dict(
            design=sha(DESIGN),
            source=sha(DEST / "verified.json"),
            limits=LIMITS,
            scripts={p.name: sha(p) for p in scripts},
            runtime={p.name: sha(p) for p in external},
            roster=sha(OUT / "roster.csv"),
        ),
        freeze=True,
    )
    return keys


def main(workers):
    selected = lock()
    cases = prepare("verify", workers)
    all_codes = materialize()
    programs = {h: all_codes[h] for h in selected}
    controls = {k: control_code(k) for k in set(selected.values())}
    assert sum(len(cases[k]) for k in selected.values()) == 1204
    outputs = {}
    for budget in LIMITS:
        run(OUT, budget, cases, programs, controls, workers)
        for t in ["controls", "checks"] + (["repeat"] if budget == "larger" else []):
            f = OUT / f"{budget}-{t}.csv"
            outputs[f.name] = sha(f)
    save(
        OUT / "complete.json",
        dict(plan=sha(OUT / "plan.json"), outputs=outputs),
        freeze=True,
    )


if __name__ == "__main__":
    api = argparse.ArgumentParser()
    api.add_argument("--workers", type=int, default=6)
    main(api.parse_args().workers)
