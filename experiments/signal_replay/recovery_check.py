"""Run the frozen stress cases on all 761 relevant program identities, twice."""

import argparse
from collections import Counter
import os

from diagnostics import table, write_csv
from execution import audit_subset
from extended_checks import additional, LABELS, digest
from freeze import OUT, SEED
from paid_worker import extract
from recovery_roster import BASE, DEST
from recovery_scale import LOG, PLAN, prepare
from selection import records, read, save, sha
from tracked_history import roster, tasks


def materialize():
    assert not os.environ["CUDA_VISIBLE_DEVICES"] and SEED == 42
    assert read(PLAN)["frame"] == sha(DEST / "frame.json")
    todo = {r["program"]: r["id"] for r in table(DEST / "selected.csv")}
    historical, _ = roster(tasks())
    result = {h: p for h, p in historical.items() if h in todo}
    assert len(result) == 754
    for m in "WUM":
        root = OUT / "probe" / m
        meta = read(root / "summary.json")
        for i in range(16):
            p = root / f"part-{i}.jsonl"
            assert sha(p) == meta["files"][p.name]
            for r in records(p):
                q = r["id"].split("-")[0]
                code = extract(r)
                if code:
                    h = digest([q, code])
                    if h in todo:
                        assert result.setdefault(h, (q, code)) == (q, code)
    assert len(result) == len(todo) == 761
    assert all(todo[h] == k and digest([k, c]) == h for h, (k, c) in result.items())
    return result


def check(workers):
    tests = prepare("verify", workers)
    programs = materialize()
    history = {r["program"]: r for r in table(BASE / "upstream.csv")}
    more = additional()
    missing = [h for h in programs if h not in history]
    assert len(missing) == 7
    extra = {k: more[k]["generated"] for k in tests}
    assert not any(more[k]["private"] for k in tests)
    print(
        "Ready",
        len(programs),
        sum(len(tests[q]) for q, _ in programs.values()),
        "executions per pass plus additional checks",
        flush=True,
    )

    def run(judge, k, code):
        statuses = "".join(LABELS[judge(code, (x, y))] for _, x, y in tests[k])
        return dict(statuses=statuses)

    def upstream(judge, k, code):
        return dict(statuses="".join(LABELS[judge(code, case)] for case in extra[k]))

    runs = []
    for repeat in (False, True):
        results = audit_subset(
            DEST, LOG, "checks", programs, read(PLAN)["tests"], run, workers, repeat
        )
        late = audit_subset(
            DEST,
            LOG,
            "upstream",
            {h: programs[h] for h in missing},
            digest(extra),
            upstream,
            workers,
            repeat,
        )
        by = {r["program"]: r["statuses"] for r in results}
        expansion = {r["program"]: int(set(r["statuses"]) <= {"P"}) for r in late}
        for h, (k, _) in programs.items():
            assert len(by[h]) == len(tests[k]) and set(by[h]) <= set("PWRT")
            if h in history:
                assert history[h]["id"] == k
                expansion[h] = int(history[h]["expanded"])
        runs.append((by, expansion))
    combined = []
    for h, (k, _) in sorted(programs.items()):
        a, b = (r[h] for r, _ in runs)
        x, y = (v[h] for _, v in runs)
        idx = [
            i
            for i, (name, _, _) in enumerate(tests[k])
            if not (k == "train1527" and name.endswith("-large"))
        ]
        assert idx
        combined.append(
            dict(
                id=k,
                program=h,
                first=a,
                second=b,
                runs=len(a),
                changed=int(a != b),
                passed=int(set(a) == {"P"}),
                both=int(set(a + b) == {"P"}),
                narrow=int(all(a[j] == "P" for j in idx)),
                wrong=int("W" in a),
                timeout=int("T" in a),
                runtime=int("R" in a),
                expanded=x,
                expanded_repeat=y,
                full=int(x and set(a) == {"P"}),
                both_full=int(x and y and set(a + b) == {"P"}),
            )
        )
    write_csv(DEST / "grades.csv", combined, freeze=True)
    outputs = ["grades", "checks", "checks-repeat", "upstream", "upstream-repeat"]
    costs = [
        sum(
            len(r["statuses"])
            for f in ("checks", "upstream")
            for r in table(DEST / (f + suffix + ".csv"))
        )
        for suffix in ("", "-repeat")
    ]
    save(
        DEST / "verified.json",
        dict(
            plan=sha(PLAN),
            source=sha(BASE / "upstream.csv"),
            extra=digest(extra),
            outputs={f: sha(DEST / (f + ".csv")) for f in outputs},
            identities=len(combined),
            calls=costs,
            changes=sum(r["changed"] for r in combined),
        ),
        freeze=True,
    )
    print(
        "Checks",
        costs,
        Counter((r["passed"], r["expanded"], r["changed"]) for r in combined),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--workers", type=int, default=8)
    check(p.parse_args().workers)
