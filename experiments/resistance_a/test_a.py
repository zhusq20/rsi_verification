"""After study.prepare(), run with env.sh sourced and GPUs masked."""

import os
import sys
import unittest
from contextlib import contextmanager, redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import analyze
import dispatch
import online
import study
import verifier
from measure import advantage, question

engine = online.engine


def fake_sample(policy, qs, count, start):
    return [
        dict(
            id=q["id"],
            seed=start + i * count + slot,
            slot=slot,
            tokens=[slot + 1],
            stopped=True,
            response="",
        )
        for i, q in enumerate(qs)
        for slot in range(count)
    ]


class Resistance(unittest.TestCase):
    def test_frozen_design(self):
        p = study.verify()
        self.assertEqual(engine.HERE, study.HERE)
        self.assertEqual(dispatch.base.RUN, study.RUN)
        self.assertEqual(len(p["models"]), 8)
        self.assertEqual(len(set(study.JOBS)), 16)
        self.assertEqual(
            study.read(study.ZERO / "plan.json")["frozen"],
            study.read(study.DEPTH / "plan.json")["frozen"],
        )
        ids = study.file("indices.json")
        panel = study.file("panel.json")
        a, b = (study.file(f"only-{s}.json") for s in "AB")
        for q, (i, j) in ids.items():
            self.assertTrue(i != j and 0 <= i < 8 and 0 <= j < 8)
            self.assertEqual([panel[q][i], panel[q][j]], a[q] + b[q])
        for seed in study.SEEDS:
            order = study.file(f"order-{seed}.json")[800 * 32 :]
            self.assertEqual(len(order), 5 * 512)
            for start in range(0, len(order), 512):
                self.assertEqual(set(order[start : start + 512]), set(ids))
        for seed, arm in study.JOBS:
            self.assertEqual(
                study.job_spec(seed, arm),
                study.read(study.RUN / str(seed) / arm / "job.json"),
            )

    def test_p0(self):
        jobs = [dict(status="running", gpu=g) for g in (3, 5)]
        allow = dispatch.allowed
        for g in (3, 5, 7):
            self.assertFalse(allow(g, 0, jobs, 180 * 2**30))
        self.assertFalse(allow(1, 0, jobs[:1], 180 * 2**30))
        self.assertFalse(allow(1, 0, [], 180 * 2**30))
        self.assertFalse(allow(1, 0, jobs, 30 * 2**30))
        self.assertFalse(allow(1, 1, jobs, 180 * 2**30))
        self.assertTrue(allow(1, 0, jobs, 180 * 2**30))
        self.assertTrue(allow(7, 1, None, 180 * 2**30))
        self.assertFalse(allow(5, 2, None, 180 * 2**30))

    def test_continuous_idle_before_two_launches(self):
        base = dispatch.base
        free = (0, 0, set())
        busy = (0, 0, {123})
        cards = dict.fromkeys(range(3), free)
        launches = []
        clock = SimpleNamespace(ctime=lambda: "test", monotonic=lambda: now)

        def launch(job, gpu):
            launches.append((now, gpu))
            return SimpleNamespace(pid=100 + gpu, poll=lambda: None)

        def tick(seconds):
            nonlocal now
            if now == 20:
                raise StopIteration
            now += seconds

        now = 0
        clock.sleep = tick
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            with (
                patch.dict(os.environ, CONFIRM_RUN=tmp),
                patch.multiple(
                    base,
                    RUN=root,
                    CACHE=root,
                    FIRST=1,
                    JOBS=study.JOBS[:3],
                    verify=lambda: None,
                    time=clock,
                    start=dispatch.start,
                    devices=lambda: dict.fromkeys(cards, busy) if now == 5 else cards,
                ),
                patch.multiple(
                    dispatch, original_start=launch, started={}, p0_state=lambda: None
                ),
                redirect_stdout(StringIO()),
                self.assertRaises(StopIteration),
            ):
                base.main(idle_seconds=dispatch.IDLE_SECONDS)
            self.assertEqual(launches, [(20, 0), (20, 1)])
            self.assertEqual(study.read(root / "queue.json")["idle_seconds"], 10)

    def test_grpo_and_mask(self):
        values, n = advantage("1000" + "01EI" + "1111" * 29 + "T0EI")
        self.assertEqual(n, 2)
        self.assertAlmostEqual(sum(values), 0)
        self.assertAlmostEqual(values[0], 1.5, places=5)
        self.assertEqual(values[8:], [0.0] * 120)
        rows = [dict(stopped=i != 3, tokens=[1]) for i in range(4)]
        m = question(
            rows, ["1011111101", "01000000ET", "1111111111", "IIIIIIIIII"], [0, 1]
        )
        self.assertEqual(m["R"], 0.25)
        self.assertEqual(m["R_fail"], 0)
        self.assertEqual(m["cut"], 0.25)
        self.assertEqual(m["strict"], 0.25)
        self.assertEqual(m["weak_wrong"], 7 / 32)

    def test_isolated_judges(self):
        qs = next(online.chunks(42, "panel"))[1]
        rows = engine.strip(fake_sample(None, qs, 4, 1))
        rows[0]["response"] = "print(1)"
        for side in "AB":
            with (
                patch.dict(os.environ, RESISTANCE_SIDE=side),
                engine.service("paid") as judge,
            ):
                d = judge(dict(arm="rotate", target=None, rows=rows))
                self.assertEqual(d["side"], side)
                self.assertEqual(d["status"][1:], "I" * 127)
                self.assertIn(d["status"][0], "10")
                self.assertEqual(len(d["trail"]), 128)
        for mode in ("panel", "dev"):
            qs = next(online.chunks(42, mode))[1]
            with engine.service(mode) as judge:
                self.assertEqual(
                    judge(engine.strip(fake_sample(None, qs[:1], 1, 1))), ["I" * 10]
                )

    def test_cpu_one_step_and_snapshots(self):
        import torch

        self.assertEqual(os.environ["CUDA_VISIBLE_DEVICES"], "")

        class Tiny(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.table = torch.nn.Embedding(8, 8)

            def forward(self, input_ids, **kwargs):
                return SimpleNamespace(logits=self.table(input_ids))

        @contextmanager
        def service(mode):
            self.assertEqual(mode, "paid")

            def judge(req):
                with (
                    patch.object(
                        verifier, "score_masks", return_value=list("1000" * 32)
                    ),
                    patch.dict(os.environ, RESISTANCE_SIDE="A"),
                ):
                    return verifier.grade(req, None, None, None)

            yield judge

        def loss(logits, targets, adv):
            return torch.nn.functional.cross_entropy(logits, targets) * adv

        modules = dict(
            sample=SimpleNamespace(sample=fake_sample),
            rollout=SimpleNamespace(prompt=lambda tok, q: [7]),
            slime_hidden=SimpleNamespace(policy_loss=loss),
        )
        policy = SimpleNamespace(model=Tiny(), tok=None, n=64, sync=lambda: None)
        with (
            TemporaryDirectory() as folder,
            patch.dict(sys.modules, modules),
            patch.multiple(engine, service=service, LAST=801),
            patch.object(analyze, "LAST", 801),
            redirect_stdout(StringIO()),
        ):
            root = Path(folder)
            study.write(root / "job.json", study.job_spec(42, "rotate_A"))
            online.snapshot(policy, 42, root, 0)
            online.snapshot(policy, 42, root, 10)
            self.assertEqual(len(list(root.glob("panel*"))), 32)
            self.assertEqual(len(list(root.glob("dev*"))), 12)
            engine.train(
                policy,
                42,
                "rotate",
                root,
                root / "state.pt",
                study.sha(root / "job.json"),
            )
            stats = analyze.training(root, 42, "A")
            self.assertEqual(
                (stats["updates"], stats["groups"], stats["calls"]), (1, 32, 128)
            )
            self.assertTrue((root / "trained.json").exists())

    def test_report_direction_and_subtraction(self):
        ids = ["x", "y"]
        with (
            TemporaryDirectory() as folder,
            patch.multiple(analyze, RUN=Path(folder), file=lambda _: ids),
        ):
            for seed, arm in study.JOBS:
                hist, side = arm.split("_")
                path = Path(folder) / str(seed) / arm
                path.mkdir(parents=True)
                panel = {}
                for t in study.CHECKS:
                    drift = (
                        (0.25 if hist in ("rotate", "sequential1") else 0) if t else 0
                    )
                    score = (1 if side == "A" else -1) * (0.125 + drift)
                    row = dict(
                        R=score,
                        strict=0.25,
                        cut=0,
                        invalid=0,
                        A_pass=0.5,
                        B_pass=0.5,
                        A_wrong=0.25,
                        B_wrong=0.25,
                        weak_wrong=0.25,
                    )
                    panel[str(t)] = dict.fromkeys(ids, row)
                study.write(
                    path / "result.json",
                    dict(job=study.job_spec(seed, arm), panel=panel, dev=panel),
                )
            analyze.report()
            gaps = study.read(Path(folder) / "paired.json")["gaps"]
            self.assertEqual(gaps["rotate − confirm4 / 0"]["mean"], [0] * 3)
            self.assertEqual(gaps["rotate − confirm4 / 80"]["mean"], [25] * 3)
