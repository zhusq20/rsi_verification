"""Validate extracted tables and keep compact copies beside the write-up."""

import csv
import shutil
from pathlib import Path
import numpy as np
from design import OUT, ARMS, STEPS, CHECKS, save, read, digest
from probes import score_path, pair_file
from metrics import MODELS, output, paired
from correction import report as correction_report
from diagnostics import report as diagnostic_report


def checks():
    meta = read(OUT / "results.json")
    assert all(digest(OUT / f) == v for f, v in meta.items())
    assert read(OUT / "trajectory.json")["checked"]
    for a in ARMS:
        assert read(OUT / a / "complete.json") == dict(arm=a, step=STEPS)
        for j in CHECKS:
            assert read(OUT / a / f"verified-{j}.json")["meta"] == digest(
                OUT / a / f"model-{j}.json"
            )
    for a in MODELS:
        assert len(list((OUT / a).glob("answers-*.jsonl"))) == 119
        assert len(read(OUT / a / "correction.json")) == 8 * len(
            read(OUT / "correction-inputs.json")
        )
    raw = list(csv.DictReader((OUT / "questions.csv").open()))
    assert len(raw) == 476 * len(MODELS)
    for r in raw:
        assert (
            abs(
                float(r["single"])
                - sum(float(r[k]) for k in ["partial", "full", "other_single"])
            )
            < 1e-8
        )
        assert float(r["clean_partial"]) <= float(r["partial"]) <= float(r["single"])
        assert (
            float(r["full"])
            <= float(r["pass4"])
            <= float(r["pass16"])
            <= float(r["pass32"])
            <= 1.0
        )
        assert float(r["full"]) <= float(r["four"]) <= float(r["single"])
        assert float(r["full"]) <= float(r["audit"])
    means = list(csv.DictReader((OUT / "means.csv").open()))
    contrasts = list(csv.DictReader((OUT / "contrasts.csv").open()))
    for c in contrasts:
        k = c["metric"]
        d = {
            r["model"]: float(r[k])
            for r in means
            if r["split"] == c["split"] and r["band"] == c["band"]
        }
        if c["contrast"] in ("no_T", "has_T"):
            e1 = (d["A"] - d["B"] + d["C"] - d["D"]) / 2
            e2 = (d["A"] - d["C"] + d["B"] - d["D"]) / 2
            assert (
                abs((e1 if c["contrast"] == "no_T" else e2) - float(c["estimate"]))
                < 1e-9
            )
            assert abs(e1 + e2 - (d["A"] - d["D"])) < 1e-9
    return raw


def sensitivity(raw):
    # Interpret position bias and repeat likelihood analysis on similarly sized pairs.
    pairs = read(pair_file())
    stable = read(OUT / "stability.json")
    probs = {
        m: read(score_path(m, 0 if m == "base" else STEPS))["values"] for m in MODELS
    }
    out = []
    for split in ("train", "test"):
        ids = [k for k, p in pairs.items() if p["split"] == split]
        for m, vals in probs.items():
            rows = [vals[k] for k in ids if "FP" in vals[k] and "PF" in vals[k]]
            out.append(
                dict(
                    split=split,
                    model=m,
                    n=len(rows),
                    first_twice=sum(r["FP"] < 0 and r["PF"] > 0 for r in rows),
                    second_twice=sum(r["FP"] > 0 and r["PF"] < 0 for r in rows),
                    correct_twice=sum(r["FP"] < 0 and r["PF"] < 0 for r in rows),
                    partial_twice=sum(r["FP"] > 0 and r["PF"] > 0 for r in rows),
                )
            )
    output(OUT / "choice-order.csv", out)
    out = []
    for split in ("train", "test"):
        ids = [
            k
            for k, p in pairs.items()
            if p["split"] == split
            and stable[k]
            and max(p["F"]["body"], p["P"]["body"])
            < 1.2 * min(p["F"]["body"], p["P"]["body"])
            and all(p[z]["length"] == 1 + p[z]["body"] for z in "FP")
        ]
        if not ids:
            continue
        keys = ["tilt", "tilt_mean"]
        data = np.array([[[probs[m][k][t] for t in keys] for m in MODELS] for k in ids])
        out.extend(paired(data, keys, split=split))
    output(OUT / "matched-contrasts.csv", out)
    # Mechanism example selected before evaluating the final policies.
    key = "cf-996-A"
    output(
        OUT / "example.csv",
        (
            dict(
                model=r["model"],
                id=key,
                tilt=probs[r["model"]][key]["tilt"],
                full=r["full"],
                partial=r["partial"],
            )
            for r in raw
            if r["id"] == key
        ),
    )


def collect():
    correction_report()
    diagnostic_report()
    raw = checks()
    sensitivity(raw)
    dest = Path(__file__).parent / "results"
    dest.mkdir(exist_ok=True)
    names = [
        "means",
        "contrasts",
        "questions",
        "probe-means",
        "probe-contrasts",
        "choice-order",
        "matched-contrasts",
        "correction-means",
        "correction-contrasts",
        "training-windows",
        "local-summary",
        "local-groups",
        "example",
        "diagnostics",
    ]
    files = [f"{k}.csv" for k in names] + [
        "plan.json",
        "eligibility.json",
        "stability.json",
    ]
    for name in files:
        shutil.copyfile(OUT / name, dest / name)
    save(dest / "sha256.json", {n: digest(dest / n) for n in files})
    print("verified", len(raw), "question-model rows and", len(files), "summary files")


if __name__ == "__main__":
    collect()
