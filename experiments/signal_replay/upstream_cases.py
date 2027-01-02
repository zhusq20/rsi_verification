"""Separate private from generated inputs for matched development questions only."""

import argparse
from collections import defaultdict, Counter
from concurrent.futures import ThreadPoolExecutor
from codecontests_source import (
    CACHE,
    DEST,
    REVISION,
    source_files,
    read_shard,
    panels,
    normalize,
    fingerprint,
)
from selection import read, save, sha
from diagnostics import write_csv


def test_input(x):
    """Preserve leading and embedded whitespace. This matters for the tree in test86."""
    return x.rstrip("\r\n")


def pairs(tests):
    return list(map(list, zip(tests["input"], tests["output"], strict=True)))


def locate(data, workers, generated):
    """Collect only exact matches. No filtering based on any model output."""
    index = read(CACHE / "index.json")
    assert len(index) == len(data) and {x["id"] for x in index} == set(data)
    by = defaultdict(list)
    for z in index:
        assert z["question"] == fingerprint(data[z["id"]][1]["prompt"])
        by[z["shard"]].append(z)
    files = source_files()
    kind = "generated" if generated else "private"
    out = CACHE / kind
    out.mkdir(exist_ok=True)

    def one(s):
        dest = out / f"{s}.json"
        if not dest.exists():
            rows = read_shard(s, files[s], [kind + "_tests"])
            selected = {x["id"]: pairs(rows[x["row"]][kind + "_tests"]) for x in by[s]}
            save(dest, selected, freeze=True)
        values = read(dest)
        assert set(values) == {r["id"] for r in by[s]}
        print(kind, s, len(values), sum(len(v) for v in values.values()), flush=True)
        return values

    with ThreadPoolExecutor(workers) as ex:
        cases = {k: v for subset in ex.map(one, sorted(by)) for k, v in subset.items()}
    assert set(cases) == set(data)
    summary = []
    totals = Counter()
    for k, (name, q) in data.items():
        known_public = {test_input(x) for x, y in q["examples"]}
        known_extra = {(test_input(x), normalize(y)) for x, y in q["hidden"]}
        extra_inputs = {x for x, y in known_extra}
        known_inputs = known_public | extra_inputs
        checks = {(test_input(x), normalize(y)) for x, y in cases[k]}
        distinct = {x for x, y in checks}
        not_in_suite = distinct - known_inputs
        r = dict(
            id=k,
            panel=name,
            tests=len(cases[k]),
            unique_inputs=len(distinct),
            extra=len(q["hidden"]),
            same_input=len(extra_inputs & distinct),
            same_io=len(known_extra & checks),
            additional=len(not_in_suite),
        )
        totals.update({m: c for m, c in r.items() if isinstance(c, int)})
        totals.update(nonempty=int(bool(checks)), new_tasks=int(bool(not_in_suite)))
        summary.append(r)
    write_csv(DEST / (kind + ".csv"), summary)
    report = dict(
        revision=REVISION,
        source=kind,
        totals=dict(totals),
        shards={str(i): sha(out / f"{i}.json") for i in by},
    )
    save(DEST / (kind + ".json"), report)
    print(kind, totals)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--generated", action="store_true")
    p.add_argument("--workers", type=int, default=3)
    args = p.parse_args()
    locate(panels(), args.workers, args.generated)
