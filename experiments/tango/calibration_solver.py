"""Generate fresh, single-draw MATH candidates with the saved Tango generator."""

import argparse
from argparse import Namespace
import hashlib
import json
from pathlib import Path
import time

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer
from check import digest
from core import TEMPERATURE, last_box, load_questions, read_file, solve_prompt
from local import Actor

BASE = Path("runs/tango/baseline-03")
SEED = 314159
N = 2048
SHARDS = 8


def rows(file):
    return [json.loads(line) for line in file.read_text().splitlines()]


def sample_set(data, out):
    def key(row):
        return "".join(row["prompt"].split())

    train = data / "math7500_train.parquet"
    meta = {str(x["id"]): (x["level"], x["type"]) for x in read_file(str(train))}
    old = rows(BASE / "train.jsonl")
    test = load_questions(data / "test.parquet", SEED)
    seen = set(map(key, old + test))
    candidates = []
    for r in load_questions(train, SEED):
        k = key(r)
        if not r["label"] or k in seen:
            continue
        seen.add(k)
        level, subject = meta[r["id"]]
        candidates.append(dict(r, level=level, subject=subject))
    selected = candidates[:N]
    if len(selected) != N or len({r["id"] for r in selected}) != N:
        raise ValueError("Expected disjoint unique questions")
    with (out / "questions.jsonl").open("x") as f:
        for row in selected:
            print(json.dumps(row), file=f)
    return dict(
        pool=len(candidates),
        excluded_training=len(old),
        excluded_test=len(test),
        parquet_sha256=hashlib.sha256(train.read_bytes()).hexdigest(),
    )


def main(out, shard):
    cfg = json.loads((BASE / "settings.json").read_text())
    adapter = BASE / "generator"
    actual = digest(adapter)
    expected = json.loads((BASE / "complete.json").read_text())["generator"]
    if actual != expected["final"] or expected["steps"] != 8:
        raise ValueError("Solver adapter mismatch")
    if shard is None:
        split = sample_set(Path(cfg["data"]), out)
        settings = dict(
            split,
            base=cfg["model"],
            adapter=str(adapter),
            adapter_digest=actual,
            size=N,
            seed=SEED,
            shards=SHARDS,
            samples_per_question=1,
            batch=cfg["max_sequences"],
            max_new_tokens=cfg["limit"],
            temperature=TEMPERATURE["generator"],
            top_k=0,
            thinking=False,
        )
        (out / "design.json").write_text(json.dumps(settings, indent=2) + "\n")
        print(settings)
        return
    batch = cfg["max_sequences"]
    rows_ = rows(out / "questions.jsonl")[shard::SHARDS]
    tok = AutoTokenizer.from_pretrained(
        cfg["model"], padding_side="left", local_files_only=True
    )
    base = AutoModelForCausalLM.from_pretrained(
        cfg["model"],
        local_files_only=True,
        torch_dtype=torch.bfloat16,
        attn_implementation="sdpa",
    ).to("cuda")
    model = PeftModel.from_pretrained(base, str(adapter), is_trainable=False).eval()
    actor = Namespace(
        model=model, cfg=Namespace(name="generator"), device="cuda", version=8
    )
    t = time.monotonic()
    for i in range(0, len(rows_), batch):
        path = out / f"solver-{shard}-{i // batch}.jsonl"
        if path.exists():
            raise FileExistsError(path)
        group = rows_[i : i + batch]
        seed = SEED + 1000 * (i // batch + 1) + shard
        torch.manual_seed(seed)
        generated = Actor.sample(
            actor,
            tok,
            [solve_prompt(tok, r["prompt"]) for r in group],
            1,
            cfg["limit"],
            greedy=False,
        )
        with path.with_suffix(".tmp").open("w") as f:
            for r, s in zip(group, generated, strict=True):
                print(
                    json.dumps(
                        dict(
                            id=r["id"],
                            seed=seed,
                            response=s.response,
                            status=s.status.value,
                            final=last_box(s.response),
                            length=s.response_length,
                        )
                    ),
                    file=f,
                )
        path.with_suffix(".tmp").rename(path)
        print(path, round(time.monotonic() - t, 1), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--shard", type=int, choices=range(SHARDS))
    args = p.parse_args()
    main(args.out, args.shard)
