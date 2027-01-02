"""Test the P2 handoff and reporting with fake devices and private output files."""

import json
import tempfile
from pathlib import Path
from unittest.mock import patch

import contrasts
import priority
from design import SEEDS, assignment, dump


def read(p):
    return json.loads(p.read_text())


def simulate(root):
    devices = [dict(gpu=i, MiB=0) for i in range(8)]
    active = {"p2-42", "p2-137", "eval-0"}
    launches = {}
    alerts = []

    def launch(name, cards, args):
        assert name not in launches
        launches[name] = cards
        active.add(name)
        (root / f"{name}.pid").write_text("999999")
        if name.startswith("switch-"):
            assert args[-1] == "--switch-only"

    def tick():
        priority.schedule(
            devices,
            alerts,
            read,
            lambda name: "TRAINING QUEUE DRAINED EVALUATION QUEUE DRAINED",
        )
        assert not alerts, alerts

    with (
        patch.object(priority, "ROOT", root),
        patch.object(priority, "LOCAL", root),
        patch.object(priority, "alive", active.__contains__),
        patch.object(priority, "launch", launch),
    ):
        hold = root / "42/p1/held"
        hold.mkdir(parents=True)
        dump(root / "P1_PAUSED.json", dict(held=["42/p1/held"]))
        tick()
        assert not launches and not hold.exists()
        for seed in SEEDS:
            d = root / str(seed) / "p2/trunk"
            d.mkdir(parents=True)
            dump(d / "complete.json", dict(step=400, seed=seed, arm="trunk"))
            (root / f"{seed}-trunk.pt").touch()
        tick()
        assert launches == {"switch-137": "2,3"}
        active.remove("eval-0")
        tick()
        tick()
        assert launches == {"switch-137": "2,3", "switch-42": "0,1"}
        for seed in SEEDS:
            for arm in ("stay", "switch"):
                d = root / str(seed) / "p2" / arm
                d.mkdir()
                dump(d / "complete.json", dict(step=800))
        tick()
        assert len(launches) == 2
        active.clear()
        tick()
        tick()
        assert len(launches) == 10


def report(root):
    metrics = {}
    with patch.object(contrasts, "ROOT", root):
        for seed in SEEDS:
            selected = set(assignment(seed)["switch"])
            for arm in ("base", "p2/trunk", "p2/stay", "p2/switch"):
                name = f"{seed}/{arm}"
                d = root / name / "evaluation"
                d.mkdir(parents=True)
                if arm != "base":
                    dump(d.parent / "cost.json", dict(training_gpu_hours=1))
                dump(d / "complete.json", dict(generated=9680, seconds=1))
                dump(
                    d / "by_question.json",
                    {
                        key: dict(
                            R=-int(key in selected and arm == "p2/switch"),
                            strict=0,
                            M=0,
                            shared=0,
                            run_fail=0,
                            preference=0,
                        )
                        for key in contrasts.ids("train") + contrasts.ids("eval")
                    },
                )
                assert not contrasts.ready()
                metrics[name] = {}
                dump(root / "metrics.json", metrics)
        assert contrasts.ready()
        contrasts.analyze()
        data = read(root / "paired_p2.json")
        for seed in SEEDS:
            assert data["seeds"][str(seed)]["p2"]["R"]["did"]["mean"] == -1
        assert (root / "PAIRED_P2_zh.md").exists()
        assert not (root / "paired.json").exists()


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as tmp:
        simulate(Path(tmp))
        report(Path(tmp))
    print(
        "PASS P2 handoff, device exclusions, one launch per branch, 8-checkpoint paired analysis"
    )
