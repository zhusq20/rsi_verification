"""Read only PRIME-RL/Eurus-2-RL-Data math records from the pinned release."""

from collections import Counter
import hashlib
import random
from pathlib import Path

import pyarrow.compute as pc
import pyarrow.parquet as pq

SOURCE = Path("runs/tango/datasets/train.parquet")
REVISION = "9776b13264b5aaa0b16495fcf086a0a8d86fd655"
SHA256 = "16feb28654b54924307ea0b5e866f65aca4980e3b3b891a8ab68ce52b5f460dd"
SUFFIX = r"Present the answer in LaTex format: \boxed{Your answer}"
POOL_SIZE = 50_000


def norm(q):
    return "".join(q.split())


def sha256(path):
    s = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b""):
            s.update(block)
    return s.hexdigest()


def math_rows(file):
    start = 0
    for batch in file.iter_batches(batch_size=4096):
        indices = pc.indices_nonzero(pc.equal(batch["ability"], "math"))
        for i, r in zip(
            indices.to_pylist(), batch.take(indices).to_pylist(), strict=True
        ):
            msg = r["prompt"][-1]
            if msg["role"] != "user":
                raise ValueError(f"Unexpected prompt in row {start + i}")
            q = msg["content"].strip().removesuffix(SUFFIX).strip()
            label = r["reward_model"]["ground_truth"]
            yield dict(
                id=f"eurus:{start + i}", prompt=q, label=label, source=r["data_source"]
            )
        start += len(batch)


def select(rows, blocked, seed, size, pool_size=POOL_SIZE):
    """One shuffle of distinct, usable math questions. Never repeat a row to fill a batch."""
    seen = {norm(q) for q in blocked}
    candidates = []
    counts = Counter()
    for row in rows:
        counts["math"] += 1
        question, label = row["prompt"], row["label"]
        # Byte bound leaves space for the chat wrapper and 2048 generated tokens.
        if not question or not label or not label.strip():
            counts["empty"] += 1
        elif len(question.encode()) > 1900:
            counts["long"] += 1
        elif (k := norm(question)) in seen:
            counts["duplicate_or_excluded"] += 1
        else:
            seen.add(k)
            candidates.append(row)
    if not 0 < size <= pool_size <= len(candidates):
        raise ValueError(
            f"Cannot draw {size} distinct questions from pool {pool_size} with {len(candidates)} candidates"
        )
    random.Random(seed).shuffle(candidates)
    pool = candidates[:pool_size]
    selected = pool[:size]
    return selected, dict(
        counts,
        eligible=len(candidates),
        pool=pool_size,
        used=len(selected),
        sources=Counter(r["source"] for r in selected),
    )


def training_data(excluded, seed, size):
    if sha256(SOURCE) != SHA256:
        raise ValueError(f"Unexpected Eurus-2-RL release in {SOURCE}")
    file = pq.ParquetFile(SOURCE)
    train, stats = select(math_rows(file), (r["prompt"] for r in excluded), seed, size)
    return train, dict(
        repo="PRIME-RL/Eurus-2-RL-Data",
        revision=REVISION,
        sha256=SHA256,
        rows=file.metadata.num_rows,
        **stats,
    )


def initialize(path, model, seed, lr):
    """The new adapters have zero deltas. No pilot or MATH-trained weights enter RL."""
    from argparse import Namespace
    import torch
    from local import Actor

    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        actor = Actor(Namespace(hf_checkpoint=str(model), lr=lr), "cpu")
        for name, p in actor.model.named_parameters():
            if "lora_B" in name and torch.count_nonzero(p):
                raise RuntimeError("Nonzero initial adapter")
        actor.model.save_pretrained(path, safe_serialization=True)
        return actor.digest()
