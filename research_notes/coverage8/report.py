"""Count useful coverage and stress-test sensitivity to the two ordering draws."""

import csv
import random
from concurrent.futures import ProcessPoolExecutor
from collections import Counter
import multiprocessing as mp
import numpy as np
from study import read, file, verify
from .replay import run, compare, batches, CACHE, HERE, VARIANTS

SEEDS = (42, 137)
REPEATS = 64
DATA = {}
CHECKS = ("coverage8", "extra4", "all_slots")


def save(filename, rows):
    with (HERE / filename).open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def shuffled(job):
    seed, i = job
    r = random.Random(f"coverage8/{seed}/{i}")
    # Same order for both arms. Keep query order *within* an answer fixed.
    data = [
        (b, [r.sample(range(4), 4) for _ in order], tests, r.sample(p, len(p)))
        for b, order, tests, p in DATA[seed]
    ]
    base = compare(seed, data, "group8", original=False)[0]
    results = {a: compare(seed, data, a, original=False)[0] for a in CHECKS}
    return [
        dict(
            seed=seed,
            method=a,
            permutation=i,
            **{
                k: round(results[a][k] - base[k], 6)
                for k in (
                    "strict",
                    "coverage",
                    "good",
                    "wrong",
                    "wrong_pct",
                    "wrong_all_pct",
                    "twice",
                    "groups",
                    "tokens",
                )
            },
        )
        for a in CHECKS
    ]


def study():
    plan = verify()
    results, detail, diagnosis = [], [], []
    for seed in SEEDS:
        rows, freq = run(seed, 800, VARIANTS)
        results.extend(rows)
        data = DATA[seed] = batches(seed, 800)
        total = Counter()
        tens = Counter()
        passes = Counter()
        cost = Counter()
        for b, *_ in data:
            for j, q in enumerate(b["ids"]):
                for seq, m, adv, seen, length, stopped, extra, held in b["rows"][
                    4 * j : 4 * j + 4
                ]:
                    total[q] += 1
                    tens[q] += int(m == "11")
                    passes[q] += int(seq == "1" * 8)
                    cost["missing_paid"] += len(seq) - seen
                    cost["paid_run"] += extra
                    cost["new_audit"] += held * 2
        grpo = read(CACHE / str(seed) / "rotate.json")
        assert grpo["plan"] == plan["parent_sha"]
        ids = sorted(file("train-prompts.json"))
        assert set(total) == set(ids) and set(total.values()) == {200}
        strict = {
            k: {q for q, cnt in freqs.items() if cnt["good"]}
            for k, freqs in freq.items()
        }
        for name in VARIANTS:
            assert strict[name] <= strict["all8"]
        for q in ids:
            rec = grpo["records"].get(q)
            row = dict(
                seed=seed,
                question=q,
                all_four_draws_across_visits=total[q],
                any_eight=passes[q],
                any_ten=tens[q],
                grpo_hit=int(bool(rec)),
                grpo_ten=int(bool(rec and rec["winner"])),
            )
            for name in ("group8", *CHECKS, "all8"):
                for k in ("hits", "pos", "good", "wrong", "first"):
                    row[f"{name}_{k}"] = freq[name].get(q, {}).get(k, 0)
            detail.append(row)
        any_strict = {q for q in ids if tens[q]}
        diagnostic = dict(
            seed=seed,
            grpo_hit=grpo["covered"],
            grpo_strict=grpo["strict"],
            grpo_executions=grpo["calls"],
            no_eight=sum(v == 0 for v in passes.values()),
            no_ten=512 - len(any_strict),
            ten_no_contrast=len(any_strict - strict["all8"]),
            possible=len(strict["all8"]),
            missed=len(strict["all8"] - strict["group8"]),
            remaining=len(strict["all8"] - strict["coverage8"]),
            **cost,
        )
        assert (
            diagnostic["no_ten"]
            + diagnostic["ten_no_contrast"]
            + diagnostic["possible"]
            == 512
        )
        diagnosis.append(diagnostic)
        print(diagnostic, flush=True)
    save("summary.csv", results)
    save("questions.csv", detail)
    save("ceiling.csv", diagnosis)
    with ProcessPoolExecutor(6, mp_context=mp.get_context("fork")) as pool:
        sh = list(pool.map(shuffled, [(s, i) for s in SEEDS for i in range(REPEATS)]))
    sh = [r for group in sh for r in group]
    save("permutations.csv", sh)
    checks = []
    for seed, method in [(s, m) for s in SEEDS for m in CHECKS]:
        table = [u for u in sh if u["seed"] == seed and u["method"] == method]
        for k in list(sh[0])[3:]:
            d = np.array([u[k] for u in table])
            checks.append(
                dict(
                    seed=seed,
                    method=method,
                    metric=k,
                    mean=round(float(d.mean()), 4),
                    p05=round(float(np.percentile(d, 5)), 4),
                    p95=round(float(np.percentile(d, 95)), 4),
                    higher=int((d > 0).sum()),
                    equal=int((d == 0).sum()),
                    lower=int((d < 0).sum()),
                )
            )
        print(
            "joint",
            method,
            seed,
            sum(
                u["strict"] > 0 and u["wrong"] <= 0 and u["wrong_pct"] <= 0
                for u in table
            ),
            flush=True,
        )
    save("order_check.csv", checks)


if __name__ == "__main__":
    study()
