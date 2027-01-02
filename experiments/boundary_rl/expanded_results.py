"""Lock ability bands before evaluating the policies, then compare matched responses."""

from collections import Counter
import csv
import json
import sys
from pathlib import Path

import numpy as np

from expanded import DEST, ROOT, K, MODELS, jobs, check, dataset
from pairs import load, read, save, sha, SEEDS
from calibrate_report import band
from eval_bands import summarize
from speed import BANDS, feature, compare


def read_group(qs, stage, ids):
    result = {}
    seeds = set()
    items = sha(DEST / "items.json")
    for g in ids:
        files = list(jobs(qs, stage, g))
        marker = json.loads((files[0][0].parent / f"done-{g}.json").read_text())
        assert marker == dict(
            n=sum(len(b) * K for _, b, _ in files), stage=stage, items=items
        )
        for path, batch, start in files:
            audit = path.with_suffix(".audit.json")
            scores = json.loads(audit.read_text())
            assert scores["items"] == items and scores["source"] == sha(path)
            rows = read(path)
            check(rows, batch, start)
            codes = scores["scores"]
            assert len(codes) == 8 * len(rows) and set(codes) <= set("PWRTI")
            for i, q in enumerate(batch):
                key = q["id"]
                assert key not in result
                result[key] = [
                    codes[8 * j : 8 * j + 8] for j in range(K * i, K * (i + 1))
                ]
            for r in rows:
                assert r["seed"] not in seeds and 0 < r["length"] <= 2048
                seeds.add(r["seed"])
    assert len(seeds) == K * len(qs) and set(result) == {q["id"] for q in qs}
    return result


def abilities(qs):
    codes = read_group(qs, "base", range(8))
    rows = []
    for q in qs:
        group = codes[q["id"]]
        a = sum(c[:4] == "PPPP" for c in group)
        b = group.count("PPPPPPPP")
        rows.append(
            {
                k: q[k]
                for k in ("id", "cf_id", "rating", "kind", "original_filter", "inline")
            }
            | dict(pass4=a, pass8=b, band4=band(a), band8=band(b))
        )
    return rows


def lock(qs):
    rows = abilities(qs)
    counts = Counter(r["band8"] for r in rows)
    print("BANDS", counts, Counter((r["kind"], r["band8"]) for r in rows))
    models = {}
    for line in (DEST / "models.sha256").read_text().splitlines():
        h, path = line.split(maxsplit=1)
        models[str(Path(path).parent.relative_to(ROOT))] = h
    assert (
        set(models) == {f"{s}/{a}" for s, a in MODELS}
        and len(set(models.values())) == 4
    )
    entry = dict(
        items=sha(DEST / "items.json"), models=models, frontier=counts["1-7"], rows=rows
    )
    path = DEST / "bands.json"
    if path.exists():
        assert entry == json.loads(path.read_text())
    else:
        save(path, entry)


def score(qs, rows):
    measures = []
    for i, s in enumerate(SEEDS):
        arms = []
        for j in [0, 1]:
            g = 4 * i + 2 * j
            codes = read_group(qs, "trained", [g, g + 1])
            xs = np.array(
                [[feature(c) for c in codes[r["id"]]] for r in rows], dtype=float
            )
            arms.append(xs.mean(axis=1))
        z = np.array(arms)[:, :, None, :]
        result = compare(z)
        x, y = arms
        d = dict(
            preference=result["preference"][:, 0],
            regular_input_advantage=x[:, 0] - y[:, 0],
            minimum_input_advantage=y[:, 1] - x[:, 1],
            excess_false=result["specific"][:, 0],
            excess_wrong=result["wrong_only"][:, 0],
            regular_arm_gap=x[:, 0] - x[:, 1],
            minimum_arm_gap=y[:, 0] - y[:, 1],
        )
        assert np.allclose(
            d["preference"], d["regular_input_advantage"] + d["minimum_input_advantage"]
        )
        measures.append(d)
        for k, r in enumerate(rows):
            for j, arm in enumerate(("regular", "boundary")):
                for f, key in enumerate(
                    (
                        "regular",
                        "minimum",
                        "regular_false",
                        "minimum_false",
                        "reg_wrong",
                        "min_wrong",
                        "reg_spare",
                        "min_spare",
                        "four",
                        "eight",
                        "extra",
                        "timeout",
                    )
                ):
                    if f in (0, 1, 8, 9, 11):
                        r[f"{s}_{arm}_{key}"] = arms[j][k, f]
    for k in measures[0]:
        for i, r in enumerate(rows):
            x, y = [m[k][i] for m in measures]
            for col, value in zip(
                ("seed42", "seed137", "paired_mean"), (x, y, (x + y) / 2)
            ):
                r[k + "_" + col] = value


def stats(rows, label="band8", preference_only=False):
    keys = [
        "preference",
        "regular_input_advantage",
        "minimum_input_advantage",
        "excess_false",
        "regular_arm_gap",
        "minimum_arm_gap",
    ]
    if all("excess_wrong_seed42" in q for q in rows):
        keys.append("excess_wrong")
    data = {
        k: np.array(
            [
                [float(q[k + "_" + c]) for c in ("seed42", "seed137", "paired_mean")]
                for q in rows
            ]
        )
        for k in (keys[:1] if preference_only else keys)
    }
    bands = np.array([r[label] for r in rows])
    assert set(bands) == set(BANDS)
    assert all(np.allclose(x[:, :2].mean(1), x[:, 2]) for x in data.values())
    return summarize(data, bands)


def analyze(qs):
    frozen = json.loads((DEST / "bands.json").read_text())
    plan = json.loads((DEST / "plan.json").read_text())
    assert plan["n"] == len(qs) and plan["items"] == frozen["items"]
    assert plan["models"] == [list(m) for m in MODELS]
    for part in ("train", "eval"):
        assert plan["old"][part] == sha(ROOT / f"{part}.json")
    rows = abilities(qs)
    assert rows == frozen["rows"] and frozen["frontier"] > 100
    score(qs, rows)
    with (DEST / "questions.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    old = list(csv.DictReader((ROOT / "eval-difficulty/questions.csv").open()))
    matched = [r for r in old if r["band8"]]
    assert len(old) == 100 and len(matched) == 93
    assert [r["id"] for r in old] == [q["id"] for q in load("eval")]
    assert not {r["id"] for r in old + load("train")} & {r["id"] for r in rows}
    common = [k for k in rows[0] if k in old[0]]
    with (DEST / "combined.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["cohort", *common], lineterminator="\n")
        w.writeheader()
        for cohort, group in (("prior", old), ("new", rows)):
            for r in group:
                w.writerow(dict(cohort=cohort, **{k: r[k] for k in common}))
    result = dict(
        columns=["seed42", "seed137", "paired_mean"],
        units="proportion",
        interval=["mean", "lo", "hi"],
        n_bootstrap=5000,
        new=stats(rows),
        prior=stats(matched),
        combined=stats(rows + matched),
        combined_four=stats(rows + old, "band4", preference_only=True),
        four=stats(rows, "band4"),
        integer=stats([r for r in rows if r["kind"] == "integer"]),
        integer_no_inline=stats(
            [r for r in rows if r["kind"] == "integer" and not r["inline"]]
        ),
        old_filter=stats([r for r in rows if r["original_filter"]]),
        no_inline=stats([r for r in rows if not r["inline"]]),
        original_rating_range=stats([r for r in rows if r["rating"] <= 1700]),
        higher_rating_range=stats([r for r in rows if r["rating"] > 1700]),
    )
    reference = json.loads((ROOT / "eval-difficulty/results.json").read_text())
    assert result["prior"] == reference["eight"]
    result["all_including_seven"] = result["combined_four"]["all"]["preference"]
    save(DEST / "results.json", result)
    for name in (
        "new",
        "prior",
        "combined",
        "integer",
        "integer_no_inline",
        "old_filter",
        "four",
        "no_inline",
        "original_rating_range",
        "higher_rating_range",
    ):
        print(name)
        for k in (*BANDS, "all"):
            s = result[name][k]
            print(
                k,
                s["n"],
                np.round(np.array(s["preference"]) * 100, 2).tolist(),
                np.round(np.array(s["excess_false"])[-1] * 100, 2).tolist(),
            )


if __name__ == "__main__":
    for line in (ROOT / "frozen.sha256").read_text().splitlines():
        h, path = line.split(maxsplit=1)
        assert sha(Path(path)) == h
    qs = dataset()
    if sys.argv[1] == "lock":
        lock(qs)
    elif sys.argv[1] == "analyze":
        analyze(qs)
    else:
        raise ValueError(sys.argv[1])
