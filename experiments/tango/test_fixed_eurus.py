import csv
from pathlib import Path
import tempfile
import unittest

import pyarrow as pa
import pyarrow.parquet as pq

from fixed_design import (
    ARMS,
    BATCH,
    EVAL,
    K,
    SEEDS,
    STEPS,
    intervene,
    lines,
    sampling_seed,
    save,
)
from fixed_eurus import SUFFIX, math_rows, select
from fixed_summary import summarize


class EurusTest(unittest.TestCase):
    def test_math_filter_and_original_row_numbers(self):
        def row(q, ability="math"):
            return dict(
                ability=ability,
                data_source="source",
                prompt=[
                    dict(role="system", content="format"),
                    dict(role="user", content=q + "\n\n" + SUFFIX),
                ],
                reward_model=dict(ground_truth="42"),
            )

        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "train.parquet"
            pq.write_table(
                pa.Table.from_pylist([row("skip", "code"), row("question")]), p
            )
            self.assertEqual(
                list(math_rows(pq.ParquetFile(p))),
                [dict(id="eurus:1", prompt="question", label="42", source="source")],
            )

    def test_held_out_dedup_and_no_padding(self):
        raw = [
            dict(prompt=q, label="y", source="a")
            for q in ["a b", "ab", "b c", " c ", "d", "e", "z" * 1901, ""]
        ]
        train, stats = select(raw, ["bc"], 42, 4, pool_size=4)
        self.assertEqual({r["prompt"] for r in train}, {"a b", " c ", "d", "e"})
        self.assertEqual(stats["duplicate_or_excluded"], 2)
        self.assertEqual(stats["eligible"], 4)
        self.assertEqual(select(raw, ["bc"], 42, 4, 4)[0], train)
        with self.assertRaises(ValueError):
            select(raw, ["bc"], 42, 5, pool_size=5)

    def test_budget_and_disjoint_sampling_seeds(self):
        self.assertEqual(SEEDS, (42,))
        self.assertEqual((STEPS, BATCH, K), (500, 64, 4))
        self.assertEqual(STEPS * BATCH * K, 128000)
        self.assertEqual(EVAL[-1], STEPS)
        draws = set()
        for seed in SEEDS:
            cfg = {"seed": seed, "dataset": {}}
            for step in range(1, STEPS + 1):
                start = sampling_seed(cfg, step)
                draws.update(range(start, start + BATCH * K))
            fp = intervene("fp10", 1, 0, False, False, seed)
            fn = intervene("fn5", 1, 0, True, True, seed)
            self.assertEqual(fp["draw"], fn["draw"])
        self.assertEqual(len(draws), len(SEEDS) * STEPS * BATCH * K)

    def test_summary_pairs_complete_arms_within_seed(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            panel = [dict(id=i) for i in range(500)]
            for seed in SEEDS:
                run = root / f"seed-{seed}"
                save(
                    run / "design.json",
                    dict(
                        arms=ARMS,
                        answers=K,
                        seed=seed,
                        steps=STEPS,
                        dataset=dict(repo="PRIME-RL/Eurus-2-RL-Data"),
                        eval_steps=EVAL,
                    ),
                )
                lines(run / "eval.jsonl", panel)
                lines(
                    run / "baseline/eval-0.jsonl",
                    [dict(q, correct=True, version=0) for q in panel],
                )
                for arm in ARMS:
                    for i in range(1, 9):
                        save(run / arm / f"ckpt-{i}/update.json", {})
                    if arm == "fn5":
                        continue
                    n = 300 + (5 if arm == "fp5" else 0)
                    lines(
                        run / arm / "eval-8.jsonl",
                        [dict(q, correct=q["id"] < n, version=8) for q in panel],
                    )
            summarize(root)
            with (root / "paired.csv").open() as file:
                self.assertEqual({r["step"] for r in csv.DictReader(file)}, {"0"})
            lines(
                run / "fn5/eval-8.jsonl",
                [dict(q, correct=False, version=8, status="length") for q in panel],
            )
            summarize(root)
            with (root / "paired.csv").open() as file:
                rows = list(csv.DictReader(file))
            fp = next(r for r in rows if r["step"] == "8" and r["arm"] == "fp5")
            self.assertEqual(fp["seed"], "42")
            self.assertEqual(float(fp["paired_delta_pp"]), 1.0)
            self.assertEqual(fp["correct"], "305")
            self.assertEqual(rows[-1]["step"], "8")
            self.assertEqual(
                next(r for r in rows if r["step"] == "8" and r["arm"] == "fn5")[
                    "truncated"
                ],
                "500",
            )
            self.assertNotIn("等待启动", (root / "progress.md").read_text())
            with self.assertRaises(ValueError):
                summarize(root, complete=True)


if __name__ == "__main__":
    unittest.main()
