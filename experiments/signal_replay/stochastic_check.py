"""Order-preserving execution audit of stochastic samples. No score-based selection."""

import argparse
from collections import Counter, defaultdict
from execution import audit_subset
from codecontests_source import panels
from development_cases import assemble, inputs
from diagnostics import RESULTS, write_csv
from extended_checks import additional, digest, LABELS
from freeze import HERE
from paid_worker import extract
from selection import jsonl, read, records, save, sha
from stochastic import (
    CONFIG,
    MODELS,
    N,
    PARTS,
    DEST,
    FOLDER,
    declared,
    expected,
    split,
    tasks,
    validate,
)

ROOT = DEST / "small"


def tests():
    data = panels()
    qs = tasks()
    pair = defaultdict(dict)
    original = {}
    for item in qs:
        k, v = item["id"].rsplit("-", 1)
        p = data[k][1]
        assert data[k][0] == "original"
        if v == "full":
            assert item["examples"] == p["examples"] and item["hidden"] == p["hidden"]
            original[k] = p["examples"] + p["hidden"]
        else:
            j = int(v)
            assert len(item["examples"]) == 1 and item["hidden"][0] in p["examples"]
            pair[k][j] = p["examples"].index(item["examples"][0])
    assert pair.keys() == split().keys() and len(original) == 214
    assert all(sorted(v) == [0, 1] and v[0] != v[1] for v in pair.values())
    return original, dict(pair)


def samples():
    cfg = read(CONFIG)
    assert all(cfg[k] == v for k, v in declared().items())
    proof = read(FOLDER / "summary.json")
    assert proof["meta"] == sha(CONFIG) and proof["count"] == len(MODELS) * 368 * N
    qs = tasks()
    for model in MODELS:
        folder = FOLDER / model
        assert proof["outputs"][model] == sha(folder / "summary.json")
        info = read(folder / "summary.json")
        assert all(info[k] == v for k, v in read(folder / "identity.json").items())
        assert info["model"] == model and info["metadata"] == cfg["models"][model]
        assert info["manifest"] == sha(CONFIG) and info["raw"] == expected(model)
        assert info["answers"] == len(qs) * N and len(info["files"]) == PARTS
        for j, h in enumerate(info["files"]):
            path = folder / f"gen-{j}.jsonl"
            assert h == sha(path)
            rows = records(path)
            validate(rows, j, qs)
            for r in rows:
                yield model, r


def identify(raw, original, pair):
    from monitor import terminal

    a = split()
    output = []
    programs = {}
    seen = set()
    for m, r in raw:
        k, v = r["id"].rsplit("-", 1)
        ident = (m, k, v, int(r["slot"]))
        assert ident not in seen
        seen.add(ident)
        h = ""
        matches = 0
        code = extract(r)
        if code:
            h = digest([k, code])
            programs[h] = (k, code)
            if v != "full":
                out = original[k][pair[k][int(v)]][1].split()
                matches = int(terminal(code) == out)
        output.append(
            dict(
                model=m,
                id=k,
                version=v,
                slot=r["slot"],
                seed=r["seed"],
                program=h,
                stratum="initial"
                if a.get(k)
                else "remaining"
                if k in a
                else "full_only",
                invalid=int(not code),
                cutoff=int(not r["stopped"]),
                tokens=len(r["tokens"]),
                literal_end=matches,
            )
        )
    return output, programs


def collect():
    original, pair = tests()
    output, programs = identify(samples(), original, pair)
    assert len(output) == 368 * len(MODELS) * N
    write_csv(DEST / "identities.csv", output, freeze=True)
    save(
        DEST / "audit-plan.json",
        dict(
            source=sha(CONFIG),
            files=sha(FOLDER / "summary.json"),
            selection=sha(DEST / "identities.csv"),
            programs=len(programs),
            original=digest(original),
            positions=digest(pair),
            samples=len(output),
        ),
        freeze=True,
    )
    return programs, original, pair


def execute_subset(phase, programs, spec, worker, nworkers, repeat):
    return audit_subset(DEST, FOLDER, phase, programs, spec, worker, nworkers, repeat)


def original_checks(programs, original, pair, workers):
    def score(check, k, code):
        ts = original[k]
        mandatory = set(pair.get(k, {}).values())
        status = []
        for i, t in enumerate(ts):
            # Always retain both versions' training-style evidence even after a failure.
            status.append(
                LABELS[check(code, t)]
                if i in mandatory or set(status) <= {"P"}
                else "-"
            )
        assert set(status) != {"-"} and not any(status[j] == "-" for j in mandatory)
        return dict(
            tests="".join(status),
            strict=int(set(status) == {"P"}),
            **{
                f"example_{v}": int(status[pair[k][v]] == "P") if k in pair else ""
                for v in (0, 1)
            },
        )

    info = [
        execute_subset("original", programs, "all-public-and-hidden", score, workers, r)
        for r in (False, True)
    ]
    keep = set()
    changes = Counter()
    for a, b in zip(*info, strict=True):
        assert a["program"] == b["program"] and a["id"] == b["id"]
        for m in ("strict", "tests", "example_0", "example_1"):
            changes[m] += int(a[m] != b[m])
        if int(a["strict"]) or int(b["strict"]):
            keep.add(a["program"])
    ids = {programs[h][0] for h in keep}
    save(
        DEST / "eligible.json",
        dict(
            tests=[sum(len(r["tests"].replace("-", "")) for r in a) for a in info],
            selection=sha(DEST / "audit-plan.json"),
            original=sha(DEST / "original.csv"),
            repeat=sha(DEST / "original-repeat.csv"),
            programs=sorted(keep),
            ids=sorted(ids),
            differences=changes,
        ),
        freeze=True,
    )
    print("primary recheck", dict(changes), "eligible questions", len(ids), flush=True)


def eligibility():
    x = read(DEST / "eligible.json")
    assert x["selection"] == sha(DEST / "audit-plan.json")
    assert x["original"] == sha(DEST / "original.csv") and x["repeat"] == sha(
        DEST / "original-repeat.csv"
    )
    return set(x["ids"]), set(x["programs"])


def prior():
    all_tests = inputs("original")
    manifests = {}
    for seed in (42, 142, 242):
        root = RESULTS / f"factorial-{seed}/development/original"
        if not (root / "frozen.json").is_file():
            continue
        info = read(root / "frozen.json")
        assert info["cases"] == sha(root / "cases.jsonl")
        manifests[str(seed)] = sha(root / "frozen.json")
        cases = {k: [] for k in info["new"]}
        for r in records(root / "cases.jsonl"):
            cases[r["id"]].append((r["input"], r["expected"]))
        assert sum(map(len, cases.values())) == info["tests"]
        for k, v in cases.items():
            if k in all_tests:
                assert all_tests[k] == v
            else:
                all_tests[k] = v
    return all_tests, manifests


def freeze(preview):
    from stochastic_tasks import REGISTRY, VALIDATORS, EXHAUSTED

    ids, _ = eligibility()
    old, history = prior()
    new = ids.difference(old)
    print("new tasks", len(new), sorted(int(k[4:]) for k in new))
    cases, methods = assemble(
        "original", new, REGISTRY, panels(), preview, EXHAUSTED, VALIDATORS
    )
    if preview:
        return
    assert set(VALIDATORS) <= new and set(EXHAUSTED) <= new
    jsonl(ROOT / "cases.jsonl", cases)
    jsonl(ROOT / "methods.jsonl", methods)
    save(
        ROOT / "frozen.json",
        dict(
            base=sha(DEST / "eligible.json"),
            tasks=sorted(new),
            source=sha(HERE / "stochastic_tasks.py"),
            history=history,
            old=digest(old),
            tests=len(cases),
            cases=sha(ROOT / "cases.jsonl"),
            methods=sha(ROOT / "methods.jsonl"),
            validators=sorted(VALIDATORS),
            exhausted=sorted(EXHAUSTED),
        ),
        freeze=True,
    )


def available():
    from stochastic_tasks import VALIDATORS
    from remaining_cases.constructive import ExpectedOutput

    info = read(ROOT / "frozen.json")
    assert info["source"] == sha(HERE / "stochastic_tasks.py")
    assert info["base"] == sha(DEST / "eligible.json")
    assert info["cases"] == sha(ROOT / "cases.jsonl") and info["methods"] == sha(
        ROOT / "methods.jsonl"
    )
    old, history = prior()
    assert info["history"] == history and info["old"] == digest(old)
    assert not set(info["tasks"]).intersection(old.keys())
    small = {**old, **{k: [] for k in info["tasks"]}}
    for r in records(ROOT / "cases.jsonl"):
        k = r["id"]
        y = (
            ExpectedOutput(r["input"], VALIDATORS[k])
            if k in VALIDATORS
            else r["expected"]
        )
        small[k].append((r["input"], y))
    ids, _ = eligibility()
    assert ids <= small.keys()
    assert all(small[k] or k in info["exhausted"] for k in ids)
    return small


def further(programs, workers):
    _, keep = eligibility()
    subset = {h: programs[h] for h in keep}
    small = available()
    extras = additional()
    spec = [sha(ROOT / "frozen.json"), digest(extras)]

    def score(check, k, code):
        extra = extras[k]["private"] + extras[k]["generated"]
        upstream = ""
        for t in extra:
            upstream += LABELS[check(code, t)]
            if upstream[-1] != "P":
                break
        constructed = "".join(LABELS[check(code, t)] for t in small[k])
        return dict(
            small_status=constructed,
            extra_status=upstream,
            extra_n=len(extra),
            small=int(constructed == "P" * len(small[k])),
            extra=int(upstream == "P" * len(extra)),
            checked=int(bool(small[k])),
            added=int(bool(extra)),
        )

    info = [
        execute_subset("stress", subset, spec, score, workers, r) for r in (False, True)
    ]
    changes = Counter()
    for a, b in zip(*info, strict=True):
        assert a["program"] == b["program"] and a["id"] == b["id"]
        for m in ("small", "extra", "small_status", "extra_status"):
            changes[m] += int(a[m] != b[m])
    save(
        DEST / "checks.json",
        dict(
            tests=[
                sum(len(r["small_status"]) + len(r["extra_status"]) for r in a)
                for a in info
            ],
            cases=spec,
            source=sha(DEST / "eligible.json"),
            stress=sha(DEST / "stress.csv"),
            repeat=sha(DEST / "stress-repeat.csv"),
            programs=len(keep),
            differences=changes,
        ),
        freeze=True,
    )
    print("extra recheck", dict(changes), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "action", choices=("collect", "check", "preview", "freeze", "audit")
    )
    ap.add_argument("--workers", type=int, default=6)
    opt = ap.parse_args()
    if opt.action in ("collect", "check", "audit"):
        programs, original, pair = collect()
        print("frozen", len(programs), "programs", flush=True)
        if opt.action == "check":
            original_checks(programs, original, pair, opt.workers)
        elif opt.action == "audit":
            further(programs, opt.workers)
    else:
        freeze(opt.action == "preview")
