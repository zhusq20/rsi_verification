import csv
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from fixed_analysis import evaluation
from fixed_design import (
    ARMS,
    EVAL,
    EVAL_LIMIT,
    STEPS,
    evaluation_source,
    lines,
    save,
    inline_limit,
    sampling_seed,
)
from fixed_run import placement
from length_analysis import audit, totals
from fixed_summary import summarize
from length_study import available, cases, checksum, dispatch, published


class LongStudyTest(unittest.TestCase):
    def test_protocol(self):
        self.assertEqual(EVAL_LIMIT, 4096)
        self.assertEqual(cases(0), ["baseline-0"])
        self.assertEqual(len(cases(150)), 5)
        self.assertEqual(sum(len(cases(t)) for t in EVAL if t <= 175), 41)
        self.assertEqual(sum(len(cases(t)) for t in EVAL), 106)
        self.assertEqual(EVAL[-1], 500)
        self.assertEqual(placement(list("0123")), list("01233"))
        self.assertEqual(placement(list("01234567")), list("01234"))
        with self.assertRaises(ValueError):
            placement(list("0122"))

    def test_native_long_evaluation_does_not_create_short_history(self):
        class Tokenizer:
            eos_token_id = 99
            pad_token_id = 0

            def decode(self, ids, **kwargs):
                return r"\boxed{1}" if ids[-1] == 99 else "working"

        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp) / "seed-42"
            out = root.parent / "math500-4096"
            save(
                out / "inline.json",
                dict(source="seed-42", first_step=200, max_tokens=4096),
            )
            cfg = dict(eval_limit=1536, eval_steps=EVAL, seed=42, dataset={})
            self.assertEqual(inline_limit(root, 175, cfg), 1536)
            self.assertEqual(inline_limit(root, 200, cfg), 4096)
            self.assertEqual(inline_limit(root, 500, cfg), 4096)
            save(
                root / "baseline/ckpt-200/update.json", dict(version=200, digest="test")
            )
            case = out / "baseline-200"
            save(
                case / "metadata.json",
                dict(
                    source="inline",
                    questions=500,
                    adapter="test",
                    step=200,
                    arm="baseline",
                    max_tokens=4096,
                    temperature=0,
                    max_input=824,
                    context=6144,
                ),
            )
            questions = [dict(id=i, label="1") for i in range(500)]
            raw = []
            for i, q in enumerate(questions):
                ids = [1] * 4096 if i == 0 else ([1] * 1536 if i == 1 else [1]) + [99]
                raw.append(
                    dict(
                        id=i,
                        version=200,
                        slot=i,
                        group=i,
                        seed=sampling_seed(cfg, 200) + i,
                        eval_limit=4096,
                        tokens=ids,
                        status="stop" if i else "length",
                        length=len(ids),
                        final="1" if i else None,
                        response=Tokenizer().decode(ids),
                    )
                )
            results = [
                dict(
                    {k: v for k, v in r.items() if k != "tokens"}, correct=r["slot"] > 0
                )
                for r in raw
            ]
            lines(case / "outputs.jsonl", raw)
            lines(case / "results.jsonl", results)
            lines(root / "baseline/eval-200.jsonl", results)
            with (
                patch("length_analysis.ROOT", root),
                patch("length_analysis.digest", return_value="test"),
            ):
                rows = audit("baseline-200", Tokenizer(), questions, cfg, directory=out)
            stats = totals("baseline-200", rows)
            self.assertIsNone(stats["archived_1536"])
            self.assertEqual(
                (stats["new_4096"], stats["same_run_1536"], stats["new_cut"]),
                (499, 498, 1),
            )

    def test_never_launch_during_existing_worker_or_without_space(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        save(
            Path(folder.name) / "inline.json",
            dict(backfill_devices=[0, 1, 2], first_step=200),
        )
        with (
            patch("length_study.idle_device", return_value=False),
            patch("subprocess.Popen") as child,
        ):
            self.assertEqual(dispatch(["fn10-25"]), [])
            child.assert_not_called()
        with (
            patch("length_study.idle_device", return_value=True),
            patch("length_study.OUT", Path(folder.name)),
            patch(
                "subprocess.check_output",
                return_value="0, 1200\n1, 1000\n2, 1000\n4, 140000\n",
            ),
            patch("subprocess.Popen") as child,
        ):
            self.assertEqual(dispatch(["baseline-175"]), [])
            child.assert_not_called()

    def test_publishing_uses_only_verified_five_arm_results(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            run = root / "seed-42"
            store = root / "math500-4096"
            save(
                run / "design.json",
                dict(
                    arms=ARMS,
                    answers=4,
                    seed=42,
                    steps=STEPS,
                    eval_steps=EVAL,
                    eval_limit=1536,
                    dataset={"repo": "PRIME-RL/Eurus-2-RL-Data"},
                ),
            )
            test = [dict(id=str(i)) for i in range(500)]
            lines(run / "eval.jsonl", test)

            def predictions(t, n):
                return [
                    dict(
                        q,
                        version=t,
                        correct=i < n,
                        length=100,
                        status="stop",
                        final="1",
                    )
                    for i, q in enumerate(test)
                ]

            lines(run / "baseline/eval-0.jsonl", predictions(0, 320))
            for a in ARMS:
                for t in range(1, 26):
                    save(run / a / f"ckpt-{t}/update.json", dict(version=t))
                for t in [8, 25]:
                    lines(run / a / f"eval-{t}.jsonl", predictions(t, 333))
            self.assertTrue(available(run, 0))
            self.assertTrue(available(run, 25))
            self.assertFalse(available(run, 50))
            self.assertEqual(evaluation_source(run), run)
            save(
                store / "plan.json",
                dict(
                    source="seed-42",
                    max_tokens=4096,
                    design_sha256=checksum(run / "design.json"),
                ),
            )
            for t in (0, 8, 25):
                for c in cases(t):
                    if c != "fn10-8":
                        lines(published(store, c), predictions(t, 380))
            summarize(root)
            summarize(root, archived=True)
            for filename, steps, n, cap in [
                ("paired.csv", {"0", "25"}, 380, 4096),
                ("paired-1536.csv", {"0", "8", "25"}, None, 1536),
            ]:
                with (root / filename).open() as f:
                    rows = list(csv.DictReader(f))
                self.assertEqual({r["step"] for r in rows}, steps)
                self.assertEqual({int(r["max_tokens"]) for r in rows}, {cap})
                if n:
                    self.assertEqual({int(r["correct"]) for r in rows}, {n})
            self.assertEqual(len(evaluation(run, False, {})), 10)
            self.assertEqual(len(evaluation(run, False, {}, archived=True)), 15)
            lines(published(store, "fn10-8"), predictions(8, 365))
            self.assertEqual(len(evaluation(run, False, {})), 15)
            self.assertEqual(evaluation(run, False, {})[9]["correct"], 365)
            save(run / "design.json", {})
            with self.assertRaises(ValueError):
                evaluation_source(run)


if __name__ == "__main__":
    unittest.main()
