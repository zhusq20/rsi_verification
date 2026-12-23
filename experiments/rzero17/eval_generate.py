"""One data-parallel shard of the seven math benchmarks."""

import argparse
import json
import os
from pathlib import Path

from transformers import AutoTokenizer
from vllm import LLM, SamplingParams

parser = argparse.ArgumentParser()
parser.add_argument("model")
parser.add_argument("stage")
parser.add_argument("shard", type=int)
args = parser.parse_args()
path = Path(os.environ["STORAGE_PATH"]) / "evaluation" / args.stage
path.mkdir(exist_ok=True, parents=True)
sets = json.loads((Path(os.environ["REPO"]) / "data/rzero-math7/test.json").read_text())
tok = AutoTokenizer.from_pretrained(args.model)
assert tok.chat_template
llm = LLM(
    model=args.model,
    tokenizer=args.model,
    dtype="bfloat16",
    seed=101 + args.shard,
    gpu_memory_utilization=0.18,
    max_num_seqs=128,
    max_model_len=8192,
)
system = r"Please reason step by step, and put your final answer within \boxed{}."
for mode in ["greedy", "sample32"]:
    # All tasks use greedy in the released script. Add 32 non-identical
    # samples per competition item to calculate the paper's mean@32.
    output = path / f"{mode}-{args.shard}.jsonl"
    if output.exists():
        continue
    examples = [
        (name, ex)
        for name, rows in sets.items()
        if mode == "greedy" or name in ("amc", "aime2024", "aime2025")
        for ex in rows[args.shard :: 8]
    ]
    params = SamplingParams(
        max_tokens=4096,
        stop_token_ids=[tok.eos_token_id],
        **(
            {"temperature": 0.0}
            if mode == "greedy"
            else {"n": 32, "temperature": 1.0, "top_p": 0.99}
        ),
    )
    prompts = [
        tok.apply_chat_template(
            [
                {"role": "system", "content": system},
                {"role": "user", "content": ex["question"]},
            ],
            tokenize=False,
            add_generation_prompt=True,
            add_special_tokens=True,
        )
        for _, ex in examples
    ]
    generated = llm.generate(prompts, sampling_params=params, use_tqdm=True)
    assert len(generated) == len(examples)
    with output.with_suffix(".tmp").open("w") as f:
        for (name, ex), item in zip(examples, generated):
            assert len(item.outputs) == params.n
            for k, out in enumerate(item.outputs):
                fields = dict(
                    task=name,
                    id=ex["id"],
                    mode=mode,
                    sample=k,
                    response=out.text,
                    finish=out.finish_reason,
                    generated_ids=len(out.token_ids),
                )
                print(json.dumps(fields, ensure_ascii=False), file=f)
    output.with_suffix(".tmp").replace(output)
    print(args.stage, mode, output, len(examples), params.n)
