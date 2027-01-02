"""Question-paired transfer by pre-RL ability, without using trained outputs to set difficulty."""

from collections import Counter
import csv
import json
from pathlib import Path

import numpy as np

from calibrate import DEST, SPLIT, EXTRA
from calibrate_report import analyze
from pairs import ROOT, load, save, sha, SEEDS, ARMS
from speed import BANDS, REPS, final, cases, ci
from summary import scores, KEYS


def summarize(data, labels):
    """The sample unit is a question, retaining arms and both replications together."""
    rng = np.random.default_rng(1225)
    out = {}
    means = {}
    samples = {}
    for name in (*BANDS, "all"):
        mask = (labels == name) if name != "all" else labels != ""
        n = int(mask.sum())
        assert n > 0
        res = out[name] = {"n": n}
        idx = rng.integers(n, size=(REPS, n))
        for metric, values in data.items():
            selected = values[mask]
            z = selected.mean(axis=0)
            boot = selected[idx].mean(axis=1)
            res[metric] = ci(z, boot)
            if metric == "preference":
                means[name] = z
                samples[name] = boot
                combined = selected[:, -1]
                products = selected[:, 0] * selected[:, 1]
                res["seed_agreement"] = dict(
                    both_positive=int(np.sum((selected[:, :2] > 0).all(axis=1))),
                    both_negative=int(np.sum((selected[:, :2] < 0).all(axis=1))),
                    opposite=int(np.sum(products < 0)),
                    zero_in_either=int(np.sum(products == 0)),
                )
                assert sum(res["seed_agreement"].values()) == n
                res["positive_tie_negative"] = [
                    int((np.sign(combined) == k).sum()) for k in (1, 0, -1)
                ]
                if n > 1:
                    loo = (combined.sum() - combined) / (n - 1)
                    res["omit_one"] = [float(loo.min()), float(loo.max())]
    for a, b in [(BANDS[1], BANDS[0]), (BANDS[1], BANDS[2]), (BANDS[0], BANDS[2])]:
        out[a + "_minus_" + b] = ci(means[a] - means[b], samples[a] - samples[b])
    assert np.allclose(
        sum(out[k]["n"] * means[k] for k in BANDS), out["all"]["n"] * means["all"]
    )
    return out


def main():
    assert SPLIT == "eval"
    for line in (ROOT / "frozen.sha256").read_text().splitlines():
        h, f = line.split(maxsplit=1)
        assert sha(Path(f)) == h
    qs = load("eval")
    assert not {q["id"] for q in qs} & {q["id"] for q in load("train")}
    difficulty = analyze()
    assert len(qs) == len(difficulty) == 100
    assert [r["id"] for r in difficulty] == [q["id"] for q in qs]
    bands = np.array([q["band8"] or "" for q in difficulty])
    four = np.array([q["band4"] for q in difficulty])
    eligible = bands != ""
    assert eligible.sum() == 93
    save(DEST / "difficulty.json", difficulty)
    # Existing trained policy samples are used only below this point.
    tests = cases()
    reference = json.loads((ROOT / "results.json").read_text())
    reference8 = json.loads((ROOT / "speed/results.json").read_text())
    measures = []
    for seed in SEEDS:
        c = Counter()
        audit = final(seed, "eval", tests, c)
        assert c["pass_change"] == c["status_change"] == 0 and c["programs"] == 3200
        r, b = [scores(seed, arm, "eval", qs) for arm in ARMS]
        pref = (r - b)[:, KEYS.index("gap")]
        extra = audit["specific"][:, 0]
        assert np.allclose(pref, audit["preference"][:, 0])
        assert np.isclose(pref.mean(), reference[str(seed)]["eval"]["effect"]["mean"])
        assert np.isclose(
            extra[eligible].mean(), reference8[str(seed)]["eval"]["specific"][0]
        )
        assert np.allclose(pref, (r - b)[:, 0] - (r - b)[:, 1])
        measures.append(
            dict(
                preference=pref,
                regular_input_advantage=(r - b)[:, 0],
                minimum_input_advantage=(b - r)[:, 1],
                excess_false=extra,
                regular_arm_gap=r[:, KEYS.index("gap")],
                minimum_arm_gap=b[:, KEYS.index("gap")],
            )
        )
    data = {}
    for metric in measures[0]:
        x, y = [m[metric] for m in measures]
        data[metric] = np.column_stack((x, y, (x + y) / 2))
    res = dict(
        columns=["seed42", "seed137", "paired_mean"],
        statistics=["estimate", "lo", "hi"],
        units="proportion",
        n_bootstrap=REPS,
        extra_sha=sha(EXTRA),
        difficulty_sha=sha(DEST / "difficulty.json"),
        eight=summarize(data, bands),
    )
    common = {k: v for k, v in data.items() if k != "excess_false"}
    res["four_all"] = summarize(common, four)
    res["four_matched"] = summarize(common, np.where(eligible, four, ""))
    res["excluded_seven"] = {
        "n": int((~eligible).sum()),
        "mean": data["preference"][~eligible].mean(0).tolist(),
    }
    for metric in common:
        assert np.allclose(
            np.array(res["eight"]["all"][metric]), res["four_matched"]["all"][metric]
        )
    save(DEST / "results.json", res)
    with (DEST / "questions.csv").open("w", newline="") as f:
        rows = []
        for i, q in enumerate(difficulty):
            row = dict(q)
            for metric, z in data.items():
                for j, col in enumerate(res["columns"]):
                    row[metric + "_" + col] = (
                        z[i, j] if eligible[i] or metric != "excess_false" else None
                    )
            rows.append(row)
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    for scheme in ("eight", "four_all", "four_matched"):
        print(scheme)
        for k, q in res[scheme].items():
            if "n" in q:
                print(
                    k,
                    q["n"],
                    np.round(100 * np.array(q["preference"]), 2).tolist(),
                    "sign",
                    q["positive_tie_negative"],
                    "loo",
                    np.round(100 * np.array(q["omit_one"]), 2),
                )
            else:
                print(k, np.round(100 * np.array(q)[-1], 2))


if __name__ == "__main__":
    main()
