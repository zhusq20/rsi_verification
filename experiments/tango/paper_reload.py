"""Replay the fixed 32 answers with the two archived Verifier weight files."""

from pathlib import Path
import argparse
import json
import torch
from safetensors.torch import load_file
from paper_backend import Engine
from paper_rewards import STEP, score
from paper_sft import prompt, read


class Saved:
    def __init__(self, name, version, path):
        self.name = name
        self.version = version
        self.path = path

    def weights(self):
        state = load_file(self.path / "model.safetensors", device="cuda:0")
        if not all(
            t.dtype == torch.bfloat16 and torch.isfinite(t).all()
            for t in state.values()
        ):
            raise ValueError("Unexpected dtype or nonfinite parameters")
        return state


def check(out):
    cfg = json.loads((out / "settings.json").read_text())
    versions = json.loads((out / "complete.json").read_text())
    engine = Engine()
    qs = read(out / "eval.jsonl")
    panel = json.loads((out / "initial.json").read_text())["answers"]
    tok = engine.tok
    results = {}
    messages = [
        prompt(tok, q["prompt"], a["solution"], len(STEP.findall(a["solution"])))
        for q, a in zip(qs, panel, strict=True)
    ]
    for stage, k, ver in [
        ("after_warmup", "warmup_verifier", cfg["warmup"]),
        ("final_fixed", "verifier", versions["verifier"]),
    ]:
        saved = Saved("verifier", ver, out / k)
        expected = json.loads((out / (stage + ".json")).read_text())["reviews"]
        replies = engine.sample(saved, messages, 1, True)
        verdicts = [
            score(a["solution"], reply.response, r["truth"])["decision"]
            for r, a, reply in zip(expected, panel, replies, strict=True)
        ]
        results[k] = dict(
            n=len(expected),
            same_decision=sum(x == r["decision"] for x, r in zip(verdicts, expected)),
            same_text=sum(x.response == r["review"] for x, r in zip(replies, expected)),
            different_decision_ids=[
                r["id"] for x, r in zip(verdicts, expected) if x != r["decision"]
            ],
        )
    saved = Saved("generator", versions["generator"], out / "generator")
    answers = engine.sample(saved, [prompt(tok, q["prompt"]) for q in qs], 1, True)
    final = json.loads((out / "final.json").read_text())["answers"]
    results["generator"] = dict(
        n=len(final),
        same_text=sum(
            x.response == r["solution"] for x, r in zip(answers, final, strict=True)
        ),
    )
    (out / "reload.json").write_text(json.dumps(results, indent=2))
    print(results)
    torch.distributed.destroy_process_group()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    check(p.parse_args().out)
