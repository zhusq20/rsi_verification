"""Fixed-stratum paired analysis of the two displayed versions of each training problem."""

import argparse
from collections import Counter
import json
import os
import subprocess

import numpy as np

from diagnostics import RESULTS, table, write_csv
from evaluate import identity, panel_data, validate
from freeze import HERE, OUT, PLAN, SEED, load
from monitor import terminal
from paid_worker import extract
from diagnostics import CONTRASTS, SCORES
from selection import BOTH, read, records, save, sha

MEASURES = (
    "strict",
    "joint",
    "extra10",
    "public",
    "shown",
    "literal",
    "invalid",
    "cutoff",
    "length",
    "same_code",
)


def group_of(row):
    if int(row["covered"]):
        assert int(row["bank"])
        return "requested"
    return "other_archived" if int(row["bank"]) else "absent"


def grade_again(arm):
    """Independent CPU re-execution of saved responses. Preserve original tests."""
    assert not os.environ["CUDA_VISIBLE_DEVICES"]
    folder = OUT / "probe" / arm
    dest = folder / "regrade.json"
    expected_sha = sha(folder / "summary.json")
    if not dest.is_file():
        counts = Counter()
        changed = []
        with subprocess.Popen(
            [
                "/opt/conda/bin/python",
                "-B",
                str(HERE / "evaluate.py"),
                "grade",
                "probe",
            ],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            text=True,
        ) as judge:
            assert judge.stdout.readline().strip() == "READY"
            for j in range(16):
                rs = records(folder / f"part-{j}.jsonl")
                query = [{k: r[k] for k in ("id", "response", "stopped")} for r in rs]
                print(json.dumps(query), file=judge.stdin, flush=True)
                for r, t in zip(rs, json.loads(judge.stdout.readline()), strict=True):
                    old = r["tests"]
                    counts.update(
                        programs=1,
                        tests=len(t),
                        valid_change=int(bool(old) != bool(t)),
                        changed_cases=sum(x != y for x, y in zip(old, t, strict=True)),
                        strict_change=int(
                            (bool(t) and all(x == "pass" for x in t)) != r["T"]
                        ),
                        extra10_change=int(
                            (old[-10:] == ["pass"] * 10) != (t[-10:] == ["pass"] * 10)
                        ),
                        joint_change=int((old[:2] == BOTH) != (t[:2] == BOTH)),
                        public_change=int(
                            (bool(t) and set(t[:-10]) == {"pass"})
                            != (bool(old) and set(old[:-10]) == {"pass"})
                        ),
                    )
                    if old != t:
                        changed.append(dict(id=r["id"], old=old, new=t))
            judge.stdin.close()
            assert judge.wait(timeout=60) == 0
        assert counts["programs"] == 800
        save(
            dest,
            dict(summary_sha=expected_sha, counts=dict(counts), changes=changed),
            freeze=True,
        )
    review = read(dest)
    assert review["summary_sha"] == expected_sha
    print(arm, review["counts"], flush=True)


def load_model(arm, questions, parts, strata, bank):
    folder = OUT / "probe" / arm
    assert read(folder / "identity.json") == identity(arm, "probe", questions, parts)
    original = read(folder / "summary.json")
    assert validate(folder, "probe", questions, parts) == original
    by = {r["id"]: r for j in range(parts) for r in records(folder / f"part-{j}.jsonl")}
    rows = []
    for q in questions:
        r = by[q["id"]]
        k, show = q["id"].rsplit("-", 1)
        prompt = k, int(show)
        assert (
            int(show) == q["show"]
            and len(q["examples"]) == 1
            and len(q["hidden"]) >= 11
        )
        tests = r["tests"]
        assert len(tests) == len(q["hidden"]) + 1 or not tests
        code = extract(r)
        assert bool(code) == r["valid"]
        same = int(bool(code) and prompt in bank and code == extract(bank[prompt]))
        literal = int(
            r["W"]
            and tests[1] != "pass"
            and terminal(code) == q["examples"][0][1].split()
        )
        rows.append(
            dict(
                model=arm,
                id=k,
                show=int(show),
                stratum=strata[prompt],
                tests="".join(x[0].upper() for x in tests),
                n_public=len(q["hidden"]) - 9,
                strict=int(r["T"]),
                joint=int(tests[:2] == BOTH),
                extra10=int(tests[-10:] == ["pass"] * 10),
                public=int(bool(tests) and set(tests[:-10]) == {"pass"}),
                shown=int(r["W"]),
                literal=literal,
                invalid=int(not r["valid"]),
                cutoff=int(not r["stopped"]),
                length=len(r["tokens"]),
                same_code=same,
            )
        )
    assert len(rows) == 800 and all(
        r["strict"] == r["public"] * r["extra10"] for r in rows
    )
    for m, n in (
        ("strict", "strict"),
        ("extra10", "hidden"),
        ("invalid", "invalid"),
        ("cutoff", "cutoff"),
        ("shown", "public"),
    ):
        assert original[n] == sum(r[m] for r in rows)
    return rows


def compare(rows, group):
    """Sample distinct question IDs in pairs, retaining both versions and fixed stratum membership.

    The estimand weights prompts equally. A bootstrap sample can have a different
    number of prompts when only one version of some questions is in the stratum.
    """
    subsets = {
        m: [r for r in rs if group == "all" or r["stratum"] == group]
        for m, rs in rows.items()
    }
    keys = [(r["id"], r["show"]) for r in next(iter(subsets.values()))]
    assert len(keys) == len(set(keys)) and all(
        [(r["id"], r["show"]) for r in rs] == keys for rs in subsets.values()
    )
    tasks = sorted({k for k, _ in keys})
    lookup = {k: i for i, k in enumerate(tasks)}
    index = np.array([lookup[k] for k, _ in keys])
    sizes = np.bincount(index)
    sums = {}
    totals = []
    for m, rs in subsets.items():
        values = np.array([[r[k] for k in MEASURES] for r in rs])
        a = np.zeros((len(tasks), len(MEASURES)))
        np.add.at(a, index, values)
        sums[m] = a
        totals.append(
            dict(
                model=m,
                stratum=group,
                prompts=len(rs),
                tasks=len(tasks),
                **{
                    k: int(c) if k != "length" else c / len(rs)
                    for k, c in zip(MEASURES, a.sum(0), strict=True)
                },
            )
        )
    comparisons = []
    pairs = [(a, b) for a, b in CONTRASTS if a in rows and b in rows]
    if not pairs:
        return totals, []
    scale = np.array([1 if m == "length" else 100 for m in MEASURES])
    diffs = np.hstack([(sums[a] - sums[b]) * scale for a, b in pairs])
    rng = np.random.default_rng(42200)
    draws = []
    n = len(tasks)
    # Multinomial question resampling via count matrices. Keep all prompt versions together.
    for _ in range(40):
        indices = rng.integers(n, size=(500, n))
        counts = np.bincount(
            (indices + n * np.arange(500)[:, None]).ravel(), minlength=500 * n
        ).reshape(500, n)
        draws.append((counts @ diffs) / (counts @ sizes)[:, None])
    lower, upper = np.percentile(np.vstack(draws), [2.5, 97.5], axis=0)
    for i, (a, b) in enumerate(pairs):
        for j, k in enumerate(MEASURES):
            p = i * len(MEASURES) + j
            comparisons.append(
                dict(
                    stratum=group,
                    left=a,
                    right=b,
                    metric=k,
                    prompts=len(index),
                    tasks=n,
                    diff=diffs[:, p].sum() / len(index),
                    lo=lower[p],
                    hi=upper[p],
                )
            )
    return totals, comparisons


def fixed_groups(pool, bank, fixed):
    archived = {(r["id"], int(r["show"])): group_of(r) for r in table(fixed)}
    assert set(archived) == set(bank)
    strata = {(k, j): archived.get((k, j), "absent") for k in pool for j in (0, 1)}
    assert Counter(strata.values()) == {
        "requested": 126,
        "other_archived": 294,
        "absent": 380,
    }
    assert set(bank) == {p for p, g in strata.items() if g != "absent"}
    return strata


def summarize():
    SCORES.mkdir(exist_ok=True, parents=True)
    plan, pool, _, bank = load()
    assert plan["seed"] == SEED
    fixed = RESULTS / "fixed-A/prompt_weights.csv"
    strata = fixed_groups(pool, bank, fixed)
    qs, parts = panel_data("probe")
    rows = {a: load_model(a, qs, parts, strata, bank) for a in "ASRT"}
    sums, contrasts = [], []
    for name in ("all", "requested", "other_archived", "absent"):
        s, c = compare(rows, name)
        sums.extend(s)
        contrasts.extend(c)
        print(
            name,
            [
                (r["model"], r["prompts"], r["strict"], r["joint"], r["same_code"])
                for r in s
            ],
            c[0],
        )
    write_csv(SCORES / "probe.csv", [r for rs in rows.values() for r in rs])
    write_csv(SCORES / "probe-summary.csv", sums)
    write_csv(SCORES / "probe-contrasts.csv", contrasts)
    models = {}
    for a in rows:
        folder = OUT / "probe" / a
        models[a] = dict(
            identity=read(folder / "identity.json"),
            summary_sha=sha(folder / "summary.json"),
        )
        if (folder / "regrade.json").exists():
            models[a]["recheck"] = read(folder / "regrade.json")
    save(
        SCORES / "probe-manifest.json",
        dict(
            plan_sha=sha(PLAN),
            fixed_strata=sha(fixed),
            models=models,
            files={p.name: sha(p) for p in SCORES.glob("probe*.csv")},
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--recheck", action="store_true")
    p.add_argument("--arms", default="ASRT")
    args = p.parse_args()
    if args.recheck:
        assert set(args.arms) <= set("ASRT")
        for model in args.arms:
            grade_again(model)
    else:
        summarize()
