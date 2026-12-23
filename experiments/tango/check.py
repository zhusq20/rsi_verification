"""Check the persisted run, including adapter hashes and cross-round feedback."""

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

from safetensors.torch import load_file

from core import ROLES, grade, summary
from slime.utils.types import Sample


def digest(path):
    # The rank-8 LoRA parameter order is layer, query then value, A then B.
    weights = load_file(path / "adapter_model.safetensors")

    def order(name):
        return (
            int(name.split(".layers.")[1].split(".")[0]),
            "v_proj" in name,
            "lora_B" in name,
        )

    h = hashlib.sha256()
    for k in sorted(weights, key=order):
        h.update(weights[k].float().numpy().tobytes())
    return h.hexdigest()


def check(out):
    def read(name):
        return [json.loads(s) for s in (out / name).read_text().splitlines()]

    cfg = json.loads((out / "settings.json").read_text())
    complete = json.loads((out / "complete.json").read_text())
    assert cfg["noise"] == 0
    versions = {k: 0 for k in ROLES}
    hashes = {k: complete[k]["initial"] for k in ROLES}
    traces = read("traces.jsonl")
    metrics = read("metrics.jsonl")
    train, test = read("train.jsonl"), read("eval.jsonl")
    assert not ({r["prompt"] for r in train} & {r["prompt"] for r in test})
    assert [m["stage"] for m in metrics] == ["initial"] + [
        f"train_{i + 1}" for i in range(cfg["steps"])
    ] + ["final"]
    for step, report in enumerate(metrics):
        stage = report["stage"]
        learning = stage.startswith("train_")
        rows = (
            train[(step - 1) * cfg["batch"] : step * cfg["batch"]] if learning else test
        )
        labels = {r["id"]: r["label"] for r in rows}
        data = [t for t in traces if t["stage"] == stage]
        assert Counter(t["question_id"] for t in data) == {
            k: cfg["answers"] if learning else 1 for k in labels
        }
        answers = []
        for t in data:
            assert (t["version"], t["verifier_version"]) == (
                versions["generator"],
                versions["verifier"],
            )
            assert len(t["decisions"]) == (cfg["votes"] if learning else 1)
            assert t["reward"] == t["decisions"].count(True) / len(t["decisions"])
            assert t["truth"] == grade(labels[t["question_id"]], t["response"])
            answers.append(
                Sample(
                    response=t["response"],
                    metadata=t,
                    status=Sample.Status(t["status"]),
                    reward=t["reward"],
                )
            )
        assert all(report[k] == v for k, v in summary(answers).items())
        if learning:
            for role, u in report["updates"].items():
                assert (
                    u["changed"] == (u["active"] > 0) == (u["digest"] != hashes[role])
                )
                if u["changed"]:
                    assert u["grad_norm"] > 0
                    versions[role] += 1
                assert u["version"] == versions[role]
                hashes[role] = u["digest"]
    for role in ROLES:
        assert versions[role] == complete[role]["steps"] >= 2
        assert hashes[role] == digest(out / role) == complete[role]["final"]
        assert any(
            t["stage"].startswith("train_")
            and t["version" if role == "generator" else "verifier_version"] > 0
            for t in traces
        )
    print(
        "PASS: independent scoring, rollout versions, GRPO updates and saved weights",
        versions,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("output", type=Path)
    check(p.parse_args().output)
