"""Paired resampling and structural deduplication on archived development draws."""

import ast
import csv
import random
import re
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import numpy as np

from .policy import decide
from .replay import DEV, HERE, ROOT, SEEDS, TRIALS, draws, grpo, groups, read

ARMS = ("confirm4", "group8")
METRICS = (
    "strict",
    "wrong",
    "cos_grpo10",
    "distinct_ast",
    "distinct_renamed",
    "distinct_questions",
    "active_tokens",
    "good_weight",
    "wrong_weight",
)
N = 1000


def structures(text):
    # Same fence rule as paid_worker.extract. Never run generated code.
    blocks = re.findall(r"`{3}(?:python3?|py)?[ \t]*\n(.*?)`{3}", text, re.I | re.S)
    tree = ast.parse((blocks[0] if len(blocks) == 1 else text).strip())
    exact = ast.dump(tree)
    for node in ast.walk(tree):
        if isinstance(node, ast.Name):
            node.id = "_"
        elif isinstance(node, ast.arg):
            node.arg = "_"
        elif isinstance(node, ast.FunctionDef):
            node.name = "_"
    return exact, ast.dump(tree)


@lru_cache(None)
def load(seed, source):
    data = groups(seed, source)
    root = ROOT / "hidden-confirm-zero-01" / str(seed) / source.split("/")[1]
    texts = {}
    for start in range(0, 93, 8):
        for row in read(root / f"dev-{start}.json"):
            texts.setdefault(row["id"], []).append(row["response"])
    assert sorted(texts) == sorted(read(root.parent.parent / "eval-prompts.json"))
    codes = [t for _, ts in sorted(texts.items()) for t in ts]
    assert len(codes) == len(data) * 4
    shapes = {}
    for i, text in enumerate(codes):
        if data[i // 4][i % 4][0] == "1" * 10:
            shapes[i] = structures(text)
    return data, shapes


def score(seed, source, questions, schedules):
    data, shapes = load(seed, source)
    tally = {a: [] for a in ARMS}
    ids = []
    for slots, order, tests, priority in schedules:
        rows = [4 * questions[i // 4] + i % 4 for i in slots]
        ids.extend(slots)
        for arm in ARMS:
            w, _ = decide(
                arm,
                lambda g, a, j: data[rows[g]][a][0][j] == "1",
                order,
                tests,
                priority,
            )
            tally[arm].extend(w)
    actual = [4 * questions[i // 4] + i % 4 for i in ids]
    masks = [data[i] for i in actual]
    good = np.array([[m == "1" * 10 for m, _, _ in group] for group in masks])
    wrong = np.array([["0" in m[8:] for m, _, _ in group] for group in masks])
    lengths = np.array([[n for _, _, n in group] for group in masks])
    ref = grpo(good)
    out = []
    for arm in ARMS:
        w = np.array(tally[arm])
        pos = w > 0
        kept = pos & good
        ix = [(ids[i] // 4, shapes[4 * actual[i] + j]) for i, j in zip(*np.where(kept))]
        # Copies of one question in a bootstrap sample are separate draws.
        cosine = (w * ref).sum() / np.sqrt((w * w).sum() * (ref * ref).sum())
        out.append(
            [
                kept.sum(),
                (pos & wrong).sum(),
                cosine,
                len({(q, x) for q, (x, _) in ix}),
                len({(q, x) for q, (_, x) in ix}),
                len({q for q, _ in ix}),
                lengths[w != 0].sum(),
                w[kept].sum(),
                w[pos & wrong].sum(),
            ]
        )
    return np.array(out)


def evaluate(index):
    # Negative indices reproduce the original randomizations. For a resample,
    # rerun the allocation with one new paired ordering for each seed.
    q = (
        list(range(93))
        if index < 0
        else random.Random(50100 + index).choices(range(93), k=93)
    )
    panels = []
    for seed in SEEDS:
        perms = draws(seed if index < 0 else 100000 + seed + 1000 * index, 372, 93)
        if index < 0:
            for _ in range((-index - 1) * 12):
                next(perms)
        schedules = [next(perms) for _ in range(12)]
        panels.extend(score(seed, source, q, schedules) for source in DEV)
    return np.mean(panels, axis=0)


def main():
    with ProcessPoolExecutor(max_workers=4) as pool:
        fixed = np.mean(list(pool.map(evaluate, range(-TRIALS, 0))), axis=0)
        boot = np.stack(list(pool.map(evaluate, range(N), chunksize=5)))
    limits = np.percentile(boot[:, 1] - boot[:, 0], [2.5, 97.5], axis=0)
    with (HERE / "contrasts.csv").open("w", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["metric", *ARMS, "delta", "p025", "p975"])
        for i, k in enumerate(METRICS):
            a, b = fixed[:, i]
            row = [k, *np.round([a, b, b - a, *limits[:, i]], 6)]
            writer.writerow(row)
            print(*row)


if __name__ == "__main__":
    main()
