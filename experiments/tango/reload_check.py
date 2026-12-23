"""Reload both saved adapters and compare on identical held-out inputs."""

import argparse
import json
from functools import partial
from pathlib import Path

import torch
from peft import PeftModel, set_peft_model_state_dict
from safetensors.torch import load_file
from transformers import AutoModelForCausalLM, AutoTokenizer

from core import check_prompt, solve_prompt, verdict
from diagnostics import audit as audit_errors, breakdown
from check import digest


def fixed_trajectory(out, cfg, tok, model, panel, get_logits):
    """Keep questions and proposed answers identical as the judge evolves."""
    updates = {
        r["stage"]: r["updates"]
        for r in map(json.loads, (out / "metrics.jsonl").read_text().splitlines())
    }
    trajectory = {}
    for i in range(1, cfg["steps"] + 1):
        stage = f"train_{i}"
        path = out / "history" / stage
        for role in ("generator", "verifier"):
            if digest(path / role) != updates[stage][role]["digest"]:
                raise ValueError(f"Stale weights at {stage}/{role}")
        weights = load_file(path / "verifier" / "adapter_model.safetensors")
        set_peft_model_state_dict(model, weights)
        model.eval()
        decisions = [verdict(tok.decode([j])) for j in get_logits().argmax(-1).tolist()]
        samples = [
            dict(x, decisions=[d], reward=float(d is True))
            for x, d in zip(panel, decisions, strict=True)
        ]
        trajectory[stage] = dict(breakdown(samples), decisions=decisions)
    return trajectory


@torch.inference_mode()
def audit(out):
    cfg = json.loads((out / "settings.json").read_text())
    torch.cuda.set_per_process_memory_fraction(cfg["memory_fraction"])
    tok = AutoTokenizer.from_pretrained(cfg["model"], padding_side="left")
    questions = {
        x["id"]: x["prompt"]
        for x in map(json.loads, (out / "eval.jsonl").read_text().splitlines())
    }
    panel = [
        x
        for x in map(json.loads, (out / "traces.jsonl").read_text().splitlines())
        if x["stage"] == "initial"
    ]
    assert len(panel) == len(questions) == cfg["eval_size"]
    rows = []
    for x in panel:
        q = questions[x["question_id"]]
        rows.append((solve_prompt(tok, q), check_prompt(tok, q, x["response"])))
    result = {}
    for index, role in enumerate(["generator", "verifier"]):
        base = AutoModelForCausalLM.from_pretrained(
            cfg["model"],
            local_files_only=True,
            torch_dtype=torch.bfloat16,
            attn_implementation="sdpa",
        ).to("cuda")
        model = PeftModel.from_pretrained(
            base, str(out / role), is_trainable=False
        ).eval()

        def logits(model):
            # Match the online verifier's four prompts and left-padding positions.
            parts = []
            for start in range(0, len(rows), 4):
                batch = tok(
                    [r[index] for r in rows[start : start + 4]],
                    return_tensors="pt",
                    padding=True,
                    add_special_tokens=False,
                ).to("cuda")
                pos = batch.attention_mask.long().cumsum(-1) - 1
                pos.masked_fill_(batch.attention_mask == 0, 1)
                parts.append(
                    model(**batch, position_ids=pos, logits_to_keep=1, use_cache=True)
                    .logits[:, -1]
                    .float()
                    .cpu()
                )
            return torch.cat(parts)

        with model.disable_adapter():
            initial = logits(model)
        final = logits(model)
        delta = (initial - final).abs()
        if not torch.isfinite(delta).all() or not delta.max() > 0:
            raise RuntimeError(f"{role} did not alter logits after reload")
        stats = {
            "changed_prompts": int((delta.amax(-1) > 0).sum()),
            "max_abs_logit_change": delta.max().item(),
        }
        if role == "verifier":
            stats["fixed_answers"] = [
                dict(
                    id=x["question_id"],
                    correct=x["truth"],
                    initial=verdict(tok.decode([i])),
                    final=verdict(tok.decode([j])),
                )
                for x, i, j in zip(
                    panel,
                    initial.argmax(-1).tolist(),
                    final.argmax(-1).tolist(),
                    strict=True,
                )
            ]
            if (out / "history").is_dir():
                stats["trajectory"] = fixed_trajectory(
                    out, cfg, tok, model, panel, partial(logits, model)
                )
                last = stats["trajectory"][f"train_{cfg['steps']}"]["decisions"]
                if last != [r["final"] for r in stats["fixed_answers"]]:
                    raise RuntimeError("Final and archived Verifier predictions differ")
        result[role] = stats
        del model, base
        torch.cuda.empty_cache()
    (out / "reload.json").write_text(json.dumps(result, indent=2))
    audit_errors(out)
    print(json.dumps(result))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("output", type=Path)
    audit(p.parse_args().output)
