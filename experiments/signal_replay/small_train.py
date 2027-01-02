"""Extend constructed inputs to the remaining training problems, before reading samples."""

import argparse
from bank_extended import inputs as archived, DEST as FULL
from codecontests_source import panels
from development_cases import assemble
from diagnostics import RESULTS, write_csv
from freeze import HERE, original
from remaining_cases import load
from remaining_cases.constructive import VALIDATORS, ExpectedOutput
from selection import jsonl, read, records, save, sha

DEST = RESULTS / "train-small"
DESIGN = HERE / "protocol/TRAIN_SMALL_zh.md"


def frame():
    questions, _ = original()
    new = set(questions) - set(archived())
    assert len(new) == 174
    return new


def prepare(preview):
    ids = frame()
    root = load()
    assert set(root) <= ids
    data = panels()
    rows, methods = assemble(
        "training", ids, root, data, preview, validators=VALIDATORS
    )
    if preview:
        return
    assert set(root) == ids
    write_csv(DEST / "methods.csv", methods, freeze=True)
    jsonl(DEST / "cases.jsonl", rows)
    save(
        DEST / "frozen.json",
        dict(
            tasks=len(ids),
            tests=len(rows),
            prior=sha(FULL / "frozen.json"),
            plan=sha(DESIGN),
            validators=list(VALIDATORS.keys()),
            methods=sha(DEST / "methods.csv"),
            cases=sha(DEST / "cases.jsonl"),
            modules={
                p.name: sha(p) for p in sorted((HERE / "remaining_cases").glob("*.py"))
            },
        ),
        freeze=True,
    )


def inputs():
    ref = read(DEST / "frozen.json")
    assert ref["plan"] == sha(DESIGN) and ref["prior"] == sha(FULL / "frozen.json")
    assert ref["cases"] == sha(DEST / "cases.jsonl") and ref["methods"] == sha(
        DEST / "methods.csv"
    )
    assert all(
        sha(HERE / "remaining_cases" / p) == h for p, h in ref["modules"].items()
    )
    cases = {k: [] for k in frame()}
    for r in records(DEST / "cases.jsonl"):
        g = cases[r["id"]]
        assert r["index"] == len(g) + 1
        v = VALIDATORS.get(r["id"])
        expected = ExpectedOutput(r["input"], v) if v else r["expected"]
        g.append((r["input"], expected))
    assert len(cases) == ref["tasks"] and sum(map(len, cases.values())) == ref["tests"]
    full = {**archived(), **cases}
    assert len(full) == 400 and all(full.values())
    return full


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("action", choices=["preview", "freeze", "verify"])
    args = p.parse_args()
    if args.action == "verify":
        print("questions", len(inputs()))
    else:
        prepare(args.action == "preview")
