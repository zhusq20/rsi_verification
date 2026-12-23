"""Small full-parameter Solver SFT. The Verifier never sees this training set."""

import argparse
import json
import math
import runpy
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

AUTHOR = Path("runs/tango/author")
DATA = Path("runs/tango/datasets")
MODEL = Path("data/models/Qwen3-1.7B")
templates = runpy.run_path(str(AUTHOR / "data_preprocess/system_prompt.py"))


def prompt(tok, q, solution=None, k=None):
    if solution is None:
        content = templates["GENERATOR_PROMPT_TEMPLATE"].replace("{{prompt}}", q)
    else:
        content = templates["VERIFIER_PROMPT_TEMPLATE"].format(
            problem=q, solution=solution, generator_step_count=k
        )
    return tok.apply_chat_template(
        [dict(role="user", content=content)],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=solution is None,
    )


def read(path):
    return [json.loads(s) for s in path.read_text().splitlines()]


def get_model(path, device, train):
    model = AutoModelForCausalLM.from_pretrained(
        path,
        torch_dtype=torch.bfloat16,
        attn_implementation="sdpa",
        local_files_only=True,
    ).to(device)
    return model.float().train() if train else model.requires_grad_(False).eval()


def main(args):
    torch.manual_seed(42)
    out = args.output
    out.mkdir(parents=True, exist_ok=False)
    tok = AutoTokenizer.from_pretrained(MODEL, local_files_only=True)
    model = get_model(MODEL, "cuda", True)
    opt = torch.optim.AdamW(model.parameters(), lr=5e-6, weight_decay=0.01, fused=True)
    rows = read(DATA / "concise_sft.jsonl")
    items = []
    for r in rows:
        p = tok.encode(prompt(tok, r["prompt"]), add_special_tokens=False)
        a = tok.encode(r["target"], add_special_tokens=False) + [tok.eos_token_id]
        if len(a) <= 2048 and len(p) <= 2048:
            items.append((p, a, r["id"]))
    assert len(items) >= args.steps * args.batch
    warm = math.ceil(0.1 * args.steps)
    for i in range(args.steps):
        opt.zero_grad(set_to_none=True)
        lr = 5e-6 * (
            (i + 1) / warm
            if i < warm
            else 0.5 * (1 + math.cos(math.pi * (i - warm) / (args.steps - warm)))
        )
        opt.param_groups[0]["lr"] = lr
        batch = items[i * args.batch : (i + 1) * args.batch]
        size = sum(len(a) for p, a, _ in batch)
        total = 0.0
        for p, a, _ in batch:
            ids = torch.tensor([p + a], device="cuda")
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits = model(ids, use_cache=False, logits_to_keep=len(a) + 1).logits[
                    0, :-1
                ]
                loss = (
                    torch.nn.functional.cross_entropy(
                        logits, ids[0, -len(a) :], reduction="sum"
                    )
                    / size
                )
            loss.backward()
            total += loss.item()
            del loss, logits
        norm = torch.nn.utils.clip_grad_norm_(
            model.parameters(), 1.0, error_if_nonfinite=True
        )
        opt.step()
        row = dict(
            step=i + 1, lr=lr, loss=total, norm=norm.item(), ids=[x[-1] for x in batch]
        )
        with (out / "sft.jsonl").open("a") as f:
            print(json.dumps(row), file=f)
        print(row, flush=True)
    model.bfloat16().save_pretrained(out)
    tok.save_pretrained(out)
    (out / "done").write_text("ok\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("output", type=Path)
    p.add_argument("--steps", type=int, default=24)
    p.add_argument("--batch", type=int, default=4)
    main(p.parse_args())
