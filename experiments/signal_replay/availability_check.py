"""Execute a fresh training-prompt sample in model order, deduplicated by task and code.

Each model is committed before subsequent models are scored. Interrupted checks
use only hashes and fixed chunks. The sampler never reads this output.
"""

import argparse
from collections import Counter
import os

from availability_draws import (
    PLAN_DRAWS,
    DEST,
    MODELS,
    FOLDER,
    N,
    PARTS,
    questions,
    validate,
    signature,
    metadata,
)
from codecontests_source import panels
from diagnostics import table, write_csv
from execution import audit_subset
from extended_checks import additional, digest, LABELS
from freeze import HERE, original
from paid_worker import extract
from selection import sha, save, read, records
from small_train import inputs, DEST as SMALL

BLOCKS = ("public", "ten", "small", "extra")
METRICS = ("joint", "strict", "public_small", "intersection", "expanded")


def test_stamp(tests):
    # Three constructive tasks have executable validators, whose source hashes
    # are pinned in the same manifest as the labelled small inputs.
    data = {
        k: [ts[f] for f in ("pair", "public", "ten", "extra")]
        for k, ts in sorted(tests.items())
    }
    return digest([sha(SMALL / "frozen.json"), data])


def test_panels():
    bank, _ = original()
    data = panels()
    small = inputs()
    more = additional()
    by = {}
    for k, q in bank.items():
        family, task = data[k]
        assert family == "training" and not more[k]["private"]
        p = q["pair"]
        rest = [x for x in task["examples"] if x not in p]
        assert len(p) == 2 and len(rest) + 2 == len(task["examples"])
        assert len(task["hidden"]) == 10 and small[k]
        by[k] = dict(
            pair=p,
            public=rest,
            ten=task["hidden"],
            small=small[k],
            extra=more[k]["generated"],
        )
    assert len(by) == 400
    return by


def trace(check, code, ts):
    def run(example):
        return LABELS[check(code, example)]

    result = dict(pair="".join(run(t) for t in ts["pair"]))
    for f in BLOCKS:
        z = ""
        if (
            result["pair"] == "PP"
            and (f != "ten" or set(result["public"]) <= {"P"})
            and (
                f != "extra"
                or set(result["public"] + result["ten"] + result["small"]) <= {"P"}
            )
        ):
            for t in ts[f]:
                z += run(t)
                if z[-1] != "P":
                    break
        result[f] = z
    return result


def score(r, lengths):
    assert len(r["pair"]) == 2
    joint = r["pair"] == "PP"
    passed = {}
    for f in BLOCKS:
        required = joint
        if f == "ten":
            required = required and passed["public"]
        if f == "extra":
            required = required and all(passed.values())
        emitted = r[f]
        if required:
            assert len(emitted) <= lengths[f] and set(emitted[:-1]) <= {"P"}
            assert len(emitted) == lengths[f] or (emitted and emitted[-1] != "P")
            assert set(emitted) <= set(LABELS.values())
        else:
            assert not emitted
        passed[f] = required and set(emitted) <= {"P"}
    clean = joint and passed["public"]
    return dict(
        joint=int(joint),
        strict=int(clean and passed["ten"]),
        public_small=int(clean and passed["small"]),
        intersection=int(clean and passed["ten"] and passed["small"]),
        expanded=int(all(passed.values())),
    )


def candidates(m, cfg, qs):
    folder = FOLDER / m
    info = read(folder / "summary.json")
    assert info == dict(**signature(m, cfg), count=len(qs) * N, files=info["files"])
    assert len(info["files"]) == PARTS
    for i, h in enumerate(info["files"]):
        file = folder / f"gen-{i}.jsonl"
        assert sha(file) == h
        rs = records(file)
        validate(rs, i, qs)
        yield from rs


def identify(m, rs, tests, seen):
    # The legacy monitor opens the original training schedule at import time.
    # Only the server-side path that reads programs should require it.
    from monitor import terminal

    rows = []
    programs = {}
    used = set()
    for r in rs:
        k, j = r["id"].rsplit("-", 1)
        j = int(j)
        assert (k, j, r["slot"]) not in used
        used.add((k, j, r["slot"]))
        h = ""
        code = extract(r)
        printed = 0
        if code:
            h = digest([k, code])
            printed = int(terminal(code) == tests[k]["pair"][j][1].split())
            if h not in seen:
                assert programs.setdefault(h, (k, code)) == (k, code)
        rows.append(
            dict(
                model=m,
                id=k,
                show=j,
                slot=r["slot"],
                seed=r["seed"],
                program=h,
                invalid=int(not code),
                cutoff=int(not r["stopped"]),
                tokens=len(r["tokens"]),
                literal_end=printed,
            )
        )
    return rows, programs


def check(workers, limit):
    assert not os.environ["CUDA_VISIBLE_DEVICES"]
    cfg = read(PLAN_DRAWS)
    assert all(cfg[k] == v for k, v in metadata().items())
    qs = questions()
    tests = test_panels()
    sizes = {k: {f: len(v) for f, v in ts.items()} for k, ts in tests.items()}
    spec = test_stamp(tests)
    save(
        DEST / "tests.json",
        dict(stamp=spec, sizes=sizes, config=sha(PLAN_DRAWS)),
        freeze=True,
    )
    seen = set()
    models = {}
    for m in MODELS:
        root = DEST / m
        source = FOLDER / m / "summary.json"
        done = root / "checked.json"
        if not done.is_file():
            identity, programs = identify(m, candidates(m, cfg, qs), tests, seen)
            assert len(identity) == 800 * N and not seen.intersection(programs)
            write_csv(root / "selection.csv", identity, freeze=True)
            save(
                root / "audit-plan.json",
                dict(
                    config=sha(PLAN_DRAWS),
                    generation=sha(source),
                    programs=len(programs),
                    previous=digest(sorted(seen)),
                    selection=sha(root / "selection.csv"),
                    stamp=spec,
                    software=sha(HERE / "availability_check.py"),
                ),
                freeze=True,
            )
            print(m, len(programs), "previously ungraded pairs", flush=True)

            def one(judge, k, code):
                return trace(judge, code, tests[k])

            scores = []
            costs = []
            for second in (False, True):
                rec = audit_subset(
                    root,
                    FOLDER / m / "checks",
                    "scores",
                    programs,
                    spec,
                    one,
                    workers,
                    second,
                )
                cost = Counter()
                results = {}
                for r in rec:
                    vals = score(r, sizes[r["id"]])
                    for f in ("pair", *BLOCKS):
                        cost[f] += len(r[f])
                    results[r["program"]] = (r, vals)
                scores.append(results)
                costs.append(dict(cost))
            a, b = scores
            changes = {h: [a[h], b[h]] for h in a if a[h] != b[h]}
            save(
                done,
                dict(
                    files={
                        f: sha(root / f)
                        for f in (
                            "audit-plan.json",
                            "selection.csv",
                            "scores.csv",
                            "scores-repeat.csv",
                        )
                    },
                    costs=costs,
                    changes=changes,
                ),
                freeze=True,
            )
        info = read(done)
        assert all(sha(root / f) == h for f, h in info["files"].items())
        plan = read(root / "audit-plan.json")
        assert plan["config"] == sha(PLAN_DRAWS) and plan["stamp"] == spec
        assert plan["generation"] == sha(source) and plan["previous"] == digest(
            sorted(seen)
        )
        assert plan["software"] == sha(HERE / "availability_check.py")
        new = {
            r["program"] for r in table(root / "selection.csv") if r["program"]
        } - seen
        assert len(new) == plan["programs"] and new == {
            r["program"] for r in table(root / "scores.csv")
        }
        seen.update(new)
        models[m] = sha(done)
        print(m, "complete", len(seen), len(info["changes"]), flush=True)
        if m == limit:
            break
    if limit == MODELS[-1]:
        proof = read(FOLDER / "summary.json")
        assert proof["manifest"] == sha(PLAN_DRAWS) and proof["count"] == cfg["answers"]
        assert proof["models"] == {m: sha(FOLDER / m / "summary.json") for m in MODELS}
        save(
            DEST / "checked.json",
            dict(
                models=models,
                tests=sha(DEST / "tests.json"),
                programs=len(seen),
                count=cfg["answers"],
                summary=sha(FOLDER / "summary.json"),
            ),
            freeze=True,
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--through", choices=MODELS, default=MODELS[-1])
    p.add_argument("--workers", type=int, default=8)
    args = p.parse_args()
    check(args.workers, args.through)
