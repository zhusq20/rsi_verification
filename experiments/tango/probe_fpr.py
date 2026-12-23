"""Offline audit of a fixed set of solver answers. Never writes training inputs."""

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import torch
from peft import set_peft_model_state_dict
from safetensors.torch import load_file
from transformers import AutoTokenizer
from check import digest
from core import check_prompt, last_box, verdict
from local import Actor


def metrics(data, key):
    tp = fp = tn = fn = invalid = 0
    for r in data:
        v = r[key]
        if v is None:
            invalid += 1
        elif r["truth"]:
            tp += v
            fn += not v
        else:
            fp += v
            tn += not v
    return dict(tp=tp, fn=fn, fp=fp, tn=tn, invalid=invalid)


def probe(out, dest):
    cfg = json.loads((out / "settings.json").read_text())

    def read(name):
        return [json.loads(line) for line in (out / name).read_text().splitlines()]

    test = {r["id"]: r for r in read("eval.jsonl")}
    initial = [r for r in read("traces.jsonl") if r["stage"] == "initial"]
    assert len(test) == len(initial) == cfg["eval_size"]
    torch.cuda.set_per_process_memory_fraction(0.35)
    tok = AutoTokenizer.from_pretrained(
        cfg["model"], padding_side="left", local_files_only=True
    )
    actor = Actor(
        SimpleNamespace(name="verifier", hf_checkpoint=cfg["model"], lr=cfg["lr"]),
        "cuda",
    )
    panel = []
    prompts = {
        k: []
        for k in ("initial", "gold_as_candidate", "boxed", "full_solution", "missing")
    }
    for x in initial:
        row = test[x["question_id"]]
        answer = last_box(x["response"])
        panel.append(
            dict(
                id=row["id"],
                label=row["label"],
                answer=answer,
                status=x["status"],
                truth=x["truth"],
            )
        )
        base = check_prompt(tok, row["prompt"], x["response"])
        prompts["initial"].append(base)
        pivot = "Proposed answer: "
        before, sep, tail = base.rpartition(pivot)
        assert sep and tail.startswith((answer or "Missing") + "\nIs this correct?")
        after = tail[len(answer or "Missing") :]
        for k, val in [
            ("gold_as_candidate", row["label"]),
            ("boxed", r"\boxed{" + answer + "}" if answer else "Missing"),
            ("full_solution", x["response"]),
            ("missing", "Missing"),
        ]:
            prompts[k].append(before + sep + val + after)

    def run(key, messages):
        for i in range(0, len(messages), 4):
            group = actor.sample(tok, messages[i : i + 4], 1, 1, True)
            for j, v in enumerate(group):
                panel[i + j][key] = verdict(v.response)

    for k, messages in prompts.items():
        run(k, messages)
    assert [r["initial"] for r in panel] == [r["decisions"][0] for r in initial]
    keys = ["initial", "boxed", "full_solution"]
    for m in read("metrics.jsonl"):
        stage = m["stage"]
        path = out / "history" / stage / "verifier"
        if m["updates"] and path.is_dir():
            assert digest(path) == m["updates"]["verifier"]["digest"]
            set_peft_model_state_dict(
                actor.model, load_file(path / "adapter_model.safetensors")
            )
            assert actor.digest() == m["updates"]["verifier"]["digest"]
            run(stage, prompts["initial"])
            keys.append(stage)
    completed = [r for r in panel if r["status"] == "completed" and r["answer"]]
    stats = {
        k: dict(all=metrics(panel, k), completed_boxed=metrics(completed, k))
        for k in keys
    }
    dest.write_text(json.dumps(dict(metrics=stats, panel=panel), indent=2) + "\n")
    print(stats)
    print("initial replay matches", len(panel))
    for k in ["gold_as_candidate", "missing"]:
        print(k, sum(r[k] is True for r in panel), sum(r[k] is None for r in panel))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument("dest", type=Path)
    a = p.parse_args()
    probe(a.out, a.dest)
