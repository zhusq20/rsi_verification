"""Within the training questions confirmed at step 300, search the full observed path."""

import argparse
from collections import Counter
import os

from archive_audit import legacy
from codecontests_source import panels
from diagnostics import table, write_csv
from execution import audit_subset
from extended_checks import LABELS, additional, digest
from freeze import HERE, ORIGINAL, OUT, PREFIX, SEED, SOURCE, original, source_rows
from paid_worker import extract
from selection import BOTH, groups, read, records, save, sha
from small_train import inputs, DEST as SMALL
from tracked_mask import DEST as BASE

PRE = ("1-100", "101-200", "201-300")
LATE = "AWUMSRT"
FOLDER = OUT / "tracked-history"
ROOT = BASE / "history"
DESIGN = HERE / "protocol/TRACKED_HISTORY_zh.md"
PRIOR = BASE / "pilot/paths.csv"
SCORES = SMALL / "probe/ASRT/scores.csv"


def tasks():
    assert sha(PRIOR) == read(PRIOR.parent / "report.json")["tables"][PRIOR.name]
    selected = {
        r["id"]: r for r in table(PRIOR) if int(r["confirmed"]) + int(r["unclear"])
    }
    assert (
        len(selected) == 156
        and sum(int(r["confirmed"]) for r in selected.values()) == 138
    )
    return selected


def past_and_present(order):
    for t in range(1, 301):
        group = PRE[(t - 1) // 100]
        yield (
            group,
            t,
            legacy(order, "matched", t) if t <= 200 else source_rows(order, t),
        )
    for m in LATE:
        for t in range(301, 401):
            yield m, t, source_rows(order, t, m, PREFIX if m == "A" else OUT)


def roster(selected):
    assert SEED == 42 and not os.environ["CUDA_VISIBLE_DEVICES"]
    assert sha(SOURCE / "matched/model-200.pt") == ORIGINAL["source_sha256"]
    pool, order = original()
    programs = {}
    rows = []
    index = Counter()
    observations = Counter()

    def add(k, r):
        code = extract(r)
        assert code and r["valid"]
        h = digest([k, code])
        assert programs.setdefault(h, (k, code)) == (k, code)
        return h

    for m, t, answers in past_and_present(order):
        for (k, j), g in groups(answers):
            if k not in selected:
                continue
            wins = sum(int(r["reward"]) for r in g)
            shown = sum(r["tests"][0] == "pass" for r in g)
            joint = sum(r["tests"] == BOTH for r in g)
            assert wins in (shown, joint)
            index[m, k, j] += 4
            observations[m] += 4
            for r in g:
                if r["tests"] != BOTH:
                    continue
                assert r["reward"] == 1 and (r["adv"] > 0) == (wins < 4)
                rows.append(
                    dict(
                        period=m,
                        step=t,
                        id=k,
                        show=j,
                        slot=r["slot"],
                        shown=shown,
                        joint=joint,
                        paid=wins,
                        positive=int(wins < 4),
                        program=add(k, r),
                        greedy_pass="",
                    )
                )
        if t % 100 == 0:
            print(
                m,
                "logged joint passes",
                len(rows),
                "programs",
                len(programs),
                flush=True,
            )
    assert len(index) == len(selected) * 2 * 10 and set(index.values()) == {16}
    assert set(observations.values()) == {len(selected) * 32}
    assert sha(SCORES) == read(SCORES.with_suffix(".json"))["file"]
    scores = {(r["model"], r["id"], int(r["show"])): r for r in table(SCORES)}
    for model in "ASRT":
        source = OUT / "probe" / model
        info = read(source / "summary.json")
        for part in range(16):
            path = source / f"part-{part}.jsonl"
            assert info["files"][path.name] == sha(path)
            for r in records(path):
                k, j = r["id"].rsplit("-", 1)
                if k not in selected:
                    continue
                j = int(j)
                q = scores[model, k, j]
                observations["greedy_" + model] += 1
                assert (r["tests"][:2] == BOTH) == bool(int(q["joint"]))
                if not int(q["joint"]):
                    continue
                h = add(k, r)
                assert h == q["program"]
                rows.append(
                    dict(
                        period="greedy_" + model,
                        step=300 if model == "A" else 400,
                        id=k,
                        show=j,
                        slot="",
                        shown="",
                        joint="",
                        paid="",
                        positive="",
                        program=h,
                        greedy_pass=int(q["intersection"]),
                    )
                )
    assert all(observations["greedy_" + m] == len(selected) * 2 for m in "ASRT")
    data = panels()
    original_tests = {}
    for k in selected:
        assert data[k][0] == "training"
        q = data[k][1]
        pair = pool[k]["pair"]
        rem = [a for a in q["examples"] if a not in pair]
        assert len(rem) + 2 == len(q["examples"]) and len(q["hidden"]) == 10
        original_tests[k] = pair + rem + q["hidden"]
    write_csv(ROOT / "selected.csv", rows, freeze=True)
    save(
        ROOT / "audit-plan.json",
        dict(
            design=sha(DESIGN),
            baseline=sha(PRIOR),
            greedy=sha(SCORES),
            small=sha(SMALL / "frozen.json"),
            checks=digest(original_tests),
            programs=len(programs),
            observations=dict(observations),
            selected=sha(ROOT / "selected.csv"),
        ),
        freeze=True,
    )
    return programs, original_tests


def check(workers):
    selected = tasks()
    programs, tests = roster(selected)
    hand = inputs()

    def score(judge, k, code):
        ts = "".join(LABELS[judge(code, t)] for t in tests[k])
        sm = "".join(LABELS[judge(code, t)] for t in hand[k])
        return dict(
            tests=ts,
            small=sm,
            recheck=int(ts[:2] == "PP"),
            strict=int(set(ts) == {"P"}),
            intersection=int(set(ts + sm) == {"P"}),
        )

    keep = set()
    for r in (False, True):
        results = audit_subset(
            ROOT, FOLDER, "scores", programs, "suite+small", score, workers, r
        )
        keep.update(t["program"] for t in results if int(t["intersection"]))
    plus = additional()
    requests = {h: programs[h] for h in keep}
    subset = {k: plus[k] for k in selected}
    stamp = digest(subset)

    def extra(judge, k, code):
        out = {}
        for kind in ("private", "generated"):
            c = plus[k][kind]
            s = ""
            for t in c:
                s += LABELS[judge(code, t)]
                if s[-1] != "P":
                    break
            out[kind] = s
            out[kind + "_n"] = len(c)
        return dict(
            **out, expanded=int(set(out["private"] + out["generated"]) <= {"P"})
        )

    for r in (False, True):
        audit_subset(ROOT, FOLDER, "upstream", requests, stamp, extra, workers, r)
    names = [g + s + ".csv" for g in ("scores", "upstream") for s in ("", "-repeat")]
    save(
        ROOT / "checked.json",
        dict(
            plan=sha(ROOT / "audit-plan.json"),
            extra=stamp,
            files={n: sha(ROOT / n) for n in names},
        ),
        freeze=True,
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--workers", type=int, default=5)
    check(ap.parse_args().workers)
