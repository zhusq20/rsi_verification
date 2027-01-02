"""Read-only cross-checks for the two step-400 continuation studies.

Run from the repository root with python -B -m research_notes.signal_coverage.online_results.
Reads stored verdicts only. No model calls or execution of generated programs.
"""

from collections import Counter
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
RUNS = ROOT / "runs/full_rl"
P0 = RUNS / "signal-coverage-p0-01"
CONT = RUNS / "hidden-confirm-01"
SEEDS = (42, 137)


def read(path):
    return json.loads(path.read_bytes())


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def check_inputs():
    p, c = (read(run / "plan.json") for run in (P0, CONT))
    assert p["parent_sha"] == digest(CONT / "plan.json")
    assert p["trunks"] == c["trunks"] and p["frozen"] == c["frozen"]
    for run, plan in ((P0, p), (CONT, c)):
        for name, expected in plan["frozen"].items():
            assert digest(run / name) == expected, name
    return list(read(P0 / "eval-prompts.json"))


def endpoint(run, seed, arm, ids):
    folder = run / str(seed) / arm
    result = read(folder / "result.json")
    assert (result["seed"], result["arm"]) == (seed, arm)
    assert result["plan"] == digest(run / "plan.json")
    d, t = result["dev"], result["train"]
    success = Counter()
    trunc = Counter()
    draws = Counter()
    for start in range(0, 93, 8):
        rows = read(folder / f"dev-{start}.json")
        masks = read(folder / f"strict-{start}.json")
        for row, mask in zip(rows, masks, strict=True):
            q = row["id"]
            draws[q] += 1
            success[q] += mask == "1" * 10
            trunc[q] += not row["stopped"]
            assert row["stopped"] or "I" in mask
    assert draws == Counter({q: 16 for q in ids})
    assert (
        sum(success.values()) == d["strict"] and sum(trunc.values()) == d["truncated"]
    )
    y = np.array([success[q] / 16 for q in ids])
    assert y.mean() == d["pass1"] and all(
        d["by_question"][q] == v for q, v in zip(ids, y, strict=True)
    )
    assert t["generated"] == 128 * (160 if run == P0 else 400)
    assert t["calls"] == t["generated"] * (4 if run == P0 else 1)
    assert t["unmatched"] == 0
    return y, d, t


def compare(run, reference, others, ids):
    reported = read(run / "paired.json")
    assert reported["plan"] == digest(run / "plan.json")
    idx = np.random.default_rng(20261230).integers(0, len(ids), (5000, len(ids)))
    scores = {}
    for arm in (reference, *others):
        rows = [endpoint(run, seed, arm, ids) for seed in SEEDS]
        scores[arm] = np.stack([y for y, _, _ in rows])
        means = {
            k: np.mean([t[k] for _, _, t in rows])
            for k in (
                "positive",
                "covered",
                "updates",
                "wrong_per_positive",
                "wrong_per_generation",
            )
        }
        print(
            arm,
            "Pass@1",
            scores[arm].mean(),
            "truncated",
            sum(d["truncated"] for _, d, _ in rows) / 2976,
            means,
        )
    contrasts = [(reference, arm) for arm in others]
    if run == P0:
        contrasts.append(("U", "L"))  # Exploratory, not in paired.json.
    for left, arm in contrasts:
        delta = scores[left] - scores[arm]
        mean = delta.mean(axis=0)
        ci = np.percentile(mean[idx].mean(axis=1), [2.5, 97.5])
        if left == reference:
            recorded = reported["difference"][arm]
            np.testing.assert_allclose([mean.mean(), *ci], recorded["mean"])
            np.testing.assert_allclose(
                delta.mean(axis=1), [recorded[str(s)][0] for s in SEEDS]
            )
        else:
            gains = {q: int(v * 32) for q, v in zip(ids, mean, strict=True)}
            print(
                "Exploratory net successes",
                sum(gains.values()),
                "top gains",
                Counter(gains).most_common(3),
            )
        print(
            left,
            "-",
            arm,
            "pp",
            100 * delta.mean(axis=1),
            100 * mean.mean(),
            100 * ci,
            "questions +/-/=",
            *(int(sum(x)) for x in (mean > 0, mean < 0, mean == 0)),
        )


def audited_positives(run, seed, arm):
    """Use the same row order as train_summary when joining held-out verdicts."""
    folder = run / str(seed) / arm
    train = read(folder / "result.json")["train"]
    counts, wrong = Counter(), Counter()
    for step in range(401, 561 if run == P0 else 801):
        raw = (folder / f"batch-{step}.json").read_bytes()
        assert (
            sha256(raw).hexdigest() == read(folder / f"step-{step}.json")["batch_sha"]
        )
        batch = json.loads(raw)
        audit = read(folder / f"audit-{step}.json")
        recovered = set(batch["decision"].get("recovered", []))
        pos = [
            (r["id"], i // 4 in recovered)
            for i, r in enumerate(batch["rows"])
            if r["adv"] > 0
        ]
        for key, mask in zip(pos, audit, strict=True):
            counts[key] += 1
            wrong[key] += "0" in mask
    assert (
        sum(counts.values()) == train["positive"]
        and sum(wrong.values()) == train["wrong"]
    )
    assert len({q for q, _ in counts}) == train["covered"]
    return counts, wrong


def recovered_groups(seed):
    """Within H, which comparisons and distinct questions would U omit?"""
    train = read(P0 / str(seed) / "H/result.json")["train"]
    counts, wrong = audited_positives(P0, seed, "H")
    common = {q for q, r in counts if not r}
    extra = {q for q, r in counts if r}
    assert len(extra) == train["distinct_extra"]
    n = sum(v for (_, r), v in counts.items() if r)
    assert n == train["selected_extra"] == train["shadow"]["H"] - train["shadow"]["U"]
    print(
        seed, "H trajectory", train["shadow"], "R-only questions", len(extra - common)
    )
    for recovered in (True, False):
        keys = [key for key in counts if key[1] == recovered]
        print(
            "R" if recovered else "common",
            "wrong/positive",
            sum(wrong[k] for k in keys),
            "/",
            sum(counts[k] for k in keys),
        )


def matched_coverage(seed):
    """Descriptive overlap only. Compare mean within-question rates on shared IDs."""
    data = {a: audited_positives(CONT, seed, a) for a in ("confirm4", "matched")}
    a, b = [n for n, _ in data.values()]
    assert sum(a.values()) == sum(b.values())
    shared = a.keys() & b.keys()
    print(seed, "shared questions", len(shared))
    for arm, (counts, wrong) in data.items():
        exclusive = counts.keys() - shared
        print(
            arm,
            "shared mean wrong rate",
            np.mean([wrong[k] / counts[k] for k in shared]),
            "exclusive questions",
            len(exclusive),
            "exclusive wrong/positive",
            sum(wrong[k] for k in exclusive),
            "/",
            sum(counts[k] for k in exclusive),
        )


if __name__ == "__main__":
    ids = check_inputs()
    compare(P0, "H", ("L", "U"), ids)
    compare(CONT, "confirm4", ("rotate", "matched", "sequential4"), ids)
    for seed in SEEDS:
        recovered_groups(seed)
        matched_coverage(seed)
