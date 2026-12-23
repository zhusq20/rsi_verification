"""Post-hoc sensitivity to answer extraction. No change to the main scores or training."""

from decimal import Decimal
import json
import re
from pathlib import Path
import sys

import numpy as np

from summary import STAGES

GREEDY = ["math", "minerva", "olympiad", "gsm8k"]
NUMBER = re.compile(r"[-+]?\d+(?:,\d{3})*(?:\.\d+)?")
REPO = Path(__file__).resolve().parents[2]


def missing(row):
    return row["prediction"] in ("", "None", None)


def read(folder):
    result = {k: {} for k in GREEDY}
    with (folder / "scores.jsonl").open() as f:
        for r in map(json.loads, f):
            if r["task"] in result and r["mode"] == "greedy":
                result[r["task"]][r["id"]] = r
    return result


def decompose(first, second):
    assert first.keys() == second.keys()
    counts = {}
    for idx, a in first.items():
        b = second[idx]
        pair = (
            ("missing" if missing(a) else "boxed")
            + "_to_"
            + ("missing" if missing(b) else "boxed")
        )
        cell = counts.setdefault(
            pair, {"n": 0, "correct_before": 0, "correct_after": 0}
        )
        cell["n"] += 1
        cell["correct_before"] += a["mathruler"]
        cell["correct_after"] += b["mathruler"]
    for cell in counts.values():
        cell["net"] = cell["correct_after"] - cell["correct_before"]
    return counts


def fallback(folder, scores, gold):
    # Keep scores of all originally parsed responses. Only fall back for a missing answer box.
    result = np.full(len(gold), -1, dtype=int)
    extra = []
    for p in sorted(folder.glob("greedy-*.jsonl")):
        with p.open() as f:
            for row in map(json.loads, f):
                if row["task"] != "gsm8k":
                    continue
                i = row["id"]
                assert result[i] == -1
                result[i] = scores[i]["mathruler"]
                if missing(scores[i]):
                    assert result[i] == 0
                    matches = NUMBER.findall(row["response"])
                    if matches and Decimal(matches[-1].replace(",", "")) == gold[i]:
                        result[i] = 1
                        extra.append(i)
    assert np.all(result >= 0)
    return result, sorted(extra)


def stats(root, stages):
    benchmarks = json.loads((REPO / "data/rzero-math7/test.json").read_text())
    refs = [x["answer"] for x in benchmarks["gsm8k"]]
    assert all(NUMBER.fullmatch(x) for x in refs)
    gold = [Decimal(x.replace(",", "")) for x in refs]
    tables = {}
    checks = {}
    for s in stages:
        folder = root / "evaluation" / s
        table = tables[s] = read(folder)
        for key, data in table.items():
            assert len(data) == len(benchmarks[key])
        checks[s] = fallback(folder, table["gsm8k"], gold)
    result = {"greedy_tasks": {}, "gsm8k_fallback": {}, "changes": {}}
    for s, table in tables.items():
        result["greedy_tasks"][s] = {
            k: dict(
                n=len(rows),
                missing=sum(missing(r) for r in rows.values()),
                correct=sum(r["mathruler"] for r in rows.values()),
            )
            for k, rows in table.items()
        }
        values, ids = checks[s]
        result["gsm8k_fallback"][s] = dict(
            correct=int(values.sum()),
            accuracy=round(100 * float(values.mean()), 4),
            extra_correct=len(ids),
            extra_ids=ids,
        )
    rng = np.random.default_rng(1)
    for old, new in zip(stages, stages[1:]):
        changes = {k: decompose(tables[old][k], tables[new][k]) for k in GREEDY}
        diff = checks[new][0] - checks[old][0]
        draws = rng.choice(diff, size=(5000, len(diff)), replace=True).mean(axis=1)
        changes["gsm8k_fallback"] = dict(
            delta=round(100 * float(diff.mean()), 4),
            paired_ci95=np.quantile(100 * draws, [0.025, 0.975]).round(3).tolist(),
        )
        result["changes"][old + "_to_" + new] = changes
    return result


if __name__ == "__main__":
    root = Path(sys.argv[1])
    result = stats(root, STAGES)
    (root / "format_check.json").write_text(json.dumps(result, indent=2) + "\n")
    for s, row in result["gsm8k_fallback"].items():
        print(s, row["accuracy"], row["extra_correct"])
