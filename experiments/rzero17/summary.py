"""Analyze matched questions across stages. One training seed, stratified bootstrap."""

import json
from pathlib import Path
import sys
import numpy as np

STAGES = ("base", "s1", "s2", "s3")
SCORERS = ("mathruler", "upstream_local")
TASKS = ("amc", "minerva", "math", "gsm8k", "olympiad", "aime2025", "aime2024")
SIZES = (40, 272, 500, 1319, 675, 30, 30)


def read(stage, mode):
    scores = {}
    for task, n in zip(TASKS, SIZES):
        draw = (
            32
            if mode == "paper_decoding" and task in ("amc", "aime2025", "aime2024")
            else 1
        )
        scores[task] = np.full((n, draw, len(SCORERS)), np.nan)
    for line in (stage / "scores.jsonl").read_bytes().splitlines():
        r = json.loads(line)
        mat = scores[r["task"]]
        if (mat.shape[1] == 32) != (r["mode"] == "sample32"):
            continue
        dst = mat[r["id"], r["sample"]]
        assert np.isnan(dst).all()
        dst[:] = [r[k] for k in SCORERS]
    assert all(np.isfinite(m).all() for m in scores.values())
    return {k: v.mean(axis=1) for k, v in scores.items()}


def summarize(root, mode):
    data = [read(root / "evaluation" / s, mode) for s in STAGES]
    averages = []
    boot = np.zeros((5000, len(STAGES), len(SCORERS)))
    rng = np.random.default_rng(1)
    for task, n in zip(TASKS, SIZES):
        raw = np.stack([stage[task] for stage in data], axis=1)
        averages.append(raw.mean(axis=0))
        # One resampled index list per task, shared by stages and scorers.
        for offset in range(0, len(boot), 100):
            drawn = rng.integers(n, size=(100, n))
            boot[offset : offset + 100] += raw[drawn].mean(axis=1)
    macro = 100 * np.mean(averages, axis=0)
    boot *= 100 / len(TASKS)
    result = {}
    for col, key in enumerate(SCORERS):
        deltas = {}
        for old, new in ((0, 1), (1, 2), (2, 3), (1, 3), (0, 2), (0, 3)):
            samples = boot[:, new, col] - boot[:, old, col]
            deltas[f"{STAGES[old]}_to_{STAGES[new]}"] = dict(
                points=round(float(macro[new, col] - macro[old, col]), 3),
                paired_ci95=np.quantile(samples, [0.025, 0.975]).round(3).tolist(),
            )
        result[key] = dict(
            macro=macro[:, col].round(4).tolist(),
            deltas=deltas,
            by_task={
                task: (100 * values[:, col]).round(4).tolist()
                for task, values in zip(TASKS, averages)
            },
        )
        for i, s in enumerate(STAGES):
            snapshot = json.loads(
                (root / "evaluation" / s / "summary.json").read_text()
            )
            assert np.isclose(snapshot[mode]["macro"][key], macro[i, col])
    return result


if __name__ == "__main__":
    root = Path(sys.argv[1])
    output = dict(
        stages=STAGES,
        published_figure3_qwen3_1_7b=[32.71, 39.19, 39.20, 37.03],
        paper_decoding=summarize(root, "paper_decoding"),
        all_greedy=summarize(root, "all_greedy"),
    )
    (root / "comparison.json").write_text(json.dumps(output, indent=2) + "\n")
    print(json.dumps(output["paper_decoding"], indent=2))
