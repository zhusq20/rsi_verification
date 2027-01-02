"""Compare two hidden-test selection rules on identical single-example outputs."""

from pathlib import Path
import csv
import json
import hashlib
import sys
from itertools import product

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
RUNS = ROOT / "runs/full_rl"
LOCAL = HERE / "hidden_pairs.csv"
NEW = ("142", "242")
SEEDS = NEW + ("42",)
ARMS = ("WS", "Skip-S", "SS")


def checked(path, digest):
    assert hashlib.sha256(path.read_bytes()).hexdigest() == digest
    return [json.loads(line) for line in path.read_text().splitlines()]


def labels(visible, pool):
    assert len({tuple(x.split()) for x, y in [visible] + pool}) == len(pool) + 1
    return "".join("1" if y.split() == visible[1].split() else "0" for x, y in pool)


def extract():
    src = ROOT / "experiments/ww_repair"
    digest = json.loads((src / "protocol/panel.json").read_text())["files"][
        "roster.jsonl"
    ]
    tasks = {
        q["cf_id"]: q["tests"] for q in checked(RUNS / "ww01/roster.jsonl", digest)
    }
    path = src / "results/responses.csv"
    assert (
        hashlib.sha256(path.read_bytes()).hexdigest()
        == json.loads((src / "results/evidence.json").read_text())["responses"]
    )
    with path.open() as f:
        for r in csv.DictReader(f):
            if r["mode"] != "one":
                continue
            q = tasks[r["cf"]]
            i = "ABC".index(r["variable"])
            yield (
                174,
                r["cf"],
                i - 1,
                r["seed"],
                r["arm"],
                labels(q[i], q[3:]),
                r["abc"][i],
                r["audit"],
            )

    base = RUNS / "p0-codecontests-replay-history01-s42"
    files = json.loads((base / "eval-plan.json").read_text())["files"]
    panel = [
        q
        for q in checked(base / "panel.jsonl", files["panel.jsonl"])
        if q["panel"] == "cf"
    ]
    assert len(panel) == 320 and not set(tasks).intersection(q["cf_id"] for q in panel)
    inputs = {
        r["id"]: r for r in checked(base / "questions.jsonl", files["questions.jsonl"])
    }
    code = {"pass": "p", "wrong": "w", "timeout": "t", "runtime": "r", "invalid": "i"}
    for seed, arm in product(SEEDS, ARMS):
        folder = (
            base / "evaluation" / arm
            if seed == "42"
            else RUNS / f"p0-codecontests-replay-repair02-s{seed}/eval/cf_{arm}"
        )
        digest = json.loads((folder / "summary.json").read_text())["digest"]
        results = {r["id"]: r for r in checked(folder / "results.jsonl", digest)}
        for q, v in product(panel, (0, 1)):
            key = q["id"] + "-" + str(v)
            p, r = inputs[key], results[key]
            assert p["examples"] == [q["pair"][v]]
            assert p["hidden"] == [q["pair"][1 - v]] + q["hidden"]
            assert r["public_count"] == 1 and len(r["tests"]) in (0, 12)
            t = "".join(code[k] for k in r["tests"]) or "-" * 12
            yield (
                320,
                q["cf_id"],
                v,
                seed,
                arm,
                labels(p["examples"][0], q["hidden"]),
                t[0],
                t[2:],
            )


def score(mask, shown, tests, other=None, require_shown=True):
    same = [i for i, x in enumerate(mask) if x == "1"]
    diff = [
        i for i, x in enumerate(mask) if x == "0" and (other is None or other[i] == "1")
    ]
    if not (same and diff):
        return None
    # Pair every same-output case with every different-output case.
    # Both scoring rules use the identical audit, excluding BOTH candidates.
    a = b = 0
    wrong = tests.count("w")
    if not require_shown or shown == "p":
        for i, j in product(same, diff):
            if wrong > (tests[i] == "w") + (tests[j] == "w"):
                a += tests[i] == "p"
                b += tests[j] == "p"
    return np.array([a, b, a - b]) / (len(same) * len(diff))


def analyze(panel, records, balanced=False, require_shown=True):
    arms = ARMS + (("WW", "W300") if panel == 174 else ())
    prompts = sorted({(q, v) for q, v, s, a in records})
    assert len(prompts) == 2 * panel and len(records) == len(prompts) * 3 * len(arms)
    counts, rates, uniform = {}, {}, []
    for q, v in prompts:
        m = records[q, v, "142", "WS"][0]
        opposite = records[q, str(1 - int(v)), "142", "WS"][0]
        assert not any(i == j == "1" for i, j in zip(m, opposite))
        z, u = [], []
        for s, arm in product(SEEDS, arms):
            mask, shown, tests = records[q, v, s, arm]
            assert mask == m and len(tests) == len(m) == (7 if panel == 174 else 10)
            z.append(
                score(mask, shown, tests, opposite if balanced else None, require_shown)
            )
            u.append(
                ((not require_shown or shown == "p") and "w" in tests)
                * tests.count("p")
                / len(tests)
            )
        uniform.append(u)
        if z[0] is not None:
            counts[q] = counts.get(q, 0) + 1
            rates[q] = rates.get(q, 0) + np.array(z).reshape(3, len(arms), 3)
    n = np.array(list(counts.values()))
    if balanced:
        assert (n == 2).all()
    print("Require visible pass", require_shown)
    print(
        panel,
        "balanced" if balanced else "all eligible",
        "eligible tasks",
        len(n),
        "eligible prompts",
        n.sum(),
        "both prompts",
        sum(n == 2),
    )
    values = np.array(list(rates.values())) * 100
    print(
        "arm / same / different / same minus different / uniform over pool (all prompts)"
    )
    uniform = np.mean(uniform, axis=0).reshape(3, len(arms)) * 100
    for i, arm in enumerate(arms):
        print(
            arm,
            np.round(values[:, :2, i].sum(axis=0).mean(axis=0) / n.sum(), 2),
            round(uniform[:2, i].mean(), 2),
        )
    draws = np.random.default_rng(420106).integers(len(n), size=(20000, len(n)))
    print("WS minus control / same / different / interaction (pp)")
    for i, arm in enumerate(arms[1:], 1):
        diff = values[:, :, 0] - values[:, :, i]
        print(arm, "by seed 142 242 42", (diff.sum(axis=0) / n.sum()).round(2))
        d = diff[:, :2].mean(axis=1)
        boot = d[draws].sum(axis=1) / n[draws].sum(axis=1)[:, None]
        print(
            "new / lower95 / upper95",
            np.vstack(
                [d.sum(axis=0) / n.sum(), np.percentile(boot, [2.5, 97.5], axis=0)]
            ).round(2),
        )


if __name__ == "__main__":
    if "--extract" in sys.argv:
        rows = list(extract())
        with LOCAL.open("w", newline="") as f:
            writer = csv.writer(f, lineterminator="\n")
            writer.writerow(
                "panel task display seed arm same_output_mask shown pool".split()
            )
            writer.writerows(rows)
    data = {174: {}, 320: {}}
    with LOCAL.open() as f:
        for p, q, v, s, a, m, h, t in list(csv.reader(f))[1:]:
            panel = data[int(p)]
            assert (q, v, s, a) not in panel
            panel[q, v, s, a] = (m, h, t)
    for p, rec in data.items():
        analyze(p, rec)
        analyze(p, rec, balanced=True)
        analyze(p, rec, balanced=True, require_shown=False)
