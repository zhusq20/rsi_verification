"""Preflight the author's modules in the isolated R-Zero environment."""

import os
from importlib.metadata import version
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import torch
from transformers import AutoConfig, AutoTokenizer

from examples.reward_function import caller_penalty, math
from verl.trainer.main import main as train
from verl.utils.torch_functional import get_constant_schedule_with_warmup


def main():
    for package in (
        "torch",
        "transformers",
        "vllm",
        "flash-attn",
        "ray",
        "stopit",
        "mathruler",
    ):
        print(package, version(package))
    assert (
        callable(train)
        and callable(caller_penalty.compute_score)
        and callable(math.compute_score)
    )
    base = Path(os.environ["BASE"])
    assert AutoConfig.from_pretrained(base).model_type == "qwen3"
    assert AutoTokenizer.from_pretrained(base).chat_template
    if not torch.cuda.is_available():
        raise RuntimeError("No visible CUDA device.")
    print("Visible GPUs", torch.cuda.device_count(), torch.cuda.get_device_name(0))

    value = torch.nn.Parameter(torch.tensor(0.01))
    opt = torch.optim.AdamW([value], lr=1e-6)
    schedule = get_constant_schedule_with_warmup(opt, 0)
    for step in (1, 2):
        rate = opt.param_groups[0]["lr"]
        before = value.item()
        value.grad = torch.ones_like(value)
        opt.step()
        schedule.step()
        changed = before != value.item()
        print(f"Step {step} used lr={rate}, changed={changed}")
        assert changed == (step == 2)

    # R-Zero's questioner_format ignores both columns and builds the same prompt for every row.
    path = Path(os.environ["STORAGE_PATH"]) / "prompts.parquet"
    pq.write_table(pa.table({"problem": [""] * 2560, "answer": [""] * 2560}), path)


if __name__ == "__main__":
    main()
