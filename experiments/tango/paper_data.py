"""Select disjoint Eurus math prompts and convert the public SFT solutions into steps."""

import json
import random
import re
from pathlib import Path
import pyarrow.parquet as pq
from core import load_questions, last_box

ROOT = Path("runs/tango/datasets")


def key(q):
    return "".join(q.split())


def pilot_blocks(text):
    # Keep the supplied reasoning, remove action headers and wrap each section.
    reasoning = text.split("[OUTPUT]")[0]
    parts = re.split(r"(?m)^\[[A-Z]+\]\s*$", reasoning)
    steps = []
    for part in parts:
        step = re.sub(r"(?m)^(?:Next action:.*$|# *)", "", part).strip()
        if step:
            steps.append("<step>" + step + "</step>")
    return steps


def blocks(text):
    # Only use the worked final response, excluding action plans and retries.
    if "[OUTPUT]" not in text:
        return []
    solution = text.rsplit("[OUTPUT]", 1)[1].rsplit(r"\boxed{", 1)[0].strip()
    parts = re.split(r"(?<=[.!?])\s+|\n\n+", solution)
    return [
        "<step>" + part.strip() + "</step>"
        for part in parts
        if part.strip() and len(part.strip()) > 1
    ]


def rows(file, seed):
    p = pq.ParquetFile(ROOT / file)
    rng = random.Random(seed)
    ids = iter(
        sorted(rng.sample(range(p.metadata.num_rows), min(p.metadata.num_rows, 20000)))
    )
    idx = next(ids, None)
    start = 0
    picked = []
    for b in p.iter_batches(batch_size=2048):
        if idx is None:
            break
        keep = []
        while idx is not None and idx < start + len(b):
            keep.append(idx - start)
            idx = next(ids, None)
        picked.extend((start + i, r) for i, r in zip(keep, b.take(keep).to_pylist()))
        start += len(b)
    rng.shuffle(picked)
    return picked


def main():
    test = load_questions(ROOT / "test.parquet", 43)
    seen = {key(x["prompt"]) for x in test}
    for name in ["eurus_sft", "eurus_rl", "concise_sft"]:
        sft = name != "eurus_rl"
        items = []
        for idx, r in rows("0000.parquet" if sft else "train.parquet", 42):
            if sft:
                if r["task"] != "Math" or len(r["conversations"]) < 2:
                    continue
                question = r["conversations"][0]["value"]
                solution = r["conversations"][1]["value"]
                label = last_box(solution)
                steps = (blocks if name == "concise_sft" else pilot_blocks)(solution)
                if not label or not 3 <= len(steps) <= 12:
                    continue
                target = (
                    "<think>\n"
                    + "\n".join(steps)
                    + "\n</think>\n<answer>\\boxed{"
                    + label
                    + "}</answer>"
                )
                if len(target) > (1900 if name == "concise_sft" else 4200):
                    continue
            else:
                if r["ability"] != "math":
                    continue
                question = r["prompt"][1]["content"]
                label = r["reward_model"]["ground_truth"]
            q = question.split("Present the answer in LaTex format:")[0].strip()
            if (
                not q
                or len(q) > 1800
                or key(q) in seen
                or not isinstance(label, str)
                or not label.strip()
            ):
                continue
            seen.add(key(q))
            row = dict(id=str(idx), prompt=q, label=label)
            if sft:
                row["target"] = target
            items.append(row)
            if len(items) == (256 if sft else 4096):
                break
        assert len(items) == (256 if sft else 4096)
        if name == "eurus_rl":
            seen = {key(x["prompt"]) for x in test + items}
        print(name, len(items), items[0]["prompt"][-85:])
        path = ROOT / (name + ".jsonl")
        text = "".join(json.dumps(x) + "\n" for x in items)
        if path.exists():
            assert path.read_text() == text, f"Dataset differs: {path}"
        else:
            path.write_text(text)


if __name__ == "__main__":
    main()
