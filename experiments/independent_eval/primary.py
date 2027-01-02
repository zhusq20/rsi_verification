"""Freeze the newly released CURE splits as a separate, same-source comparison."""

import random
from collections import Counter
from pathlib import Path
from census import BASE, SPLIT, history, Prior, load
import panel
from panel import RUN, SEED, read, sha, write, frozen
import os

DEST = BASE / "independent-cure-42-01"
OFFSET = 42_800_000


def prepare():
    from transformers import AutoTokenizer
    from rollout import prompt

    tok = AutoTokenizer.from_pretrained(os.environ["MODEL"])
    prior = Prior()
    for q in frozen("prompts.json") + read(panel.DEST / "reserve.json"):
        prior.add(q["prompt"], True)
    used, _, hashes = history()
    candidates, counts = read(Path("/tmp/rsi-independent-repair.json"))
    eligible = []
    rejected = {}
    for q in candidates:
        k = q["id"]
        assert k not in used
        if k in ("train2741", "train1942"):
            rejected[k] = "constructive output"
        elif len(prompt(tok, dict(id=k, prompt=q["prompt"], examples=[]))) > 2048:
            rejected[k] = "length"
        elif not prior.add(q["prompt"]):
            rejected[k] = "near duplicate"
        else:
            eligible.append(q)
    random.Random(SEED).shuffle(eligible)
    assert len({q["id"] for q in eligible}) == len(eligible)
    parent = read(panel.PLAN)
    DEST.mkdir(exist_ok=True)
    docs = {
        "prompts.json": [
            dict(id=r["id"], prompt=r["prompt"], examples=[]) for r in eligible
        ],
        "tests.json": {r["id"]: r["tests"] for r in eligible},
        "provenance.json": [dict(id=r["id"], source=r["source"]) for r in eligible],
        "audit.json": dict(
            counts=counts,
            exclusions=rejected,
            manifests=hashes,
            inputs={f: sha(SPLIT / f"code_{f}.jsonl") for f in counts},
            source_totals=Counter(q["source"] for q in eligible),
        ),
    }
    print(
        "primary",
        len(eligible),
        docs["audit.json"]["source_totals"],
        rejected,
        flush=True,
    )
    for f, data in docs.items():
        write(DEST / f, data, frozen=True)
    plan = dict(
        parent,
        n=len(eligible),
        reserve=0,
        seed_offset=OFFSET,
        data={f: sha(DEST / f) for f in docs},
        sources="CURE original repair and confirmation splits, opened by user request. Separate comparison from the expansion panel. Ten hidden tests per problem.",
        code={**parent["code"], "primary.py": sha(Path(__file__))},
        extension_sha=sha(panel.PLAN),
    )
    assert plan["source_plan"] == sha(RUN / "plan.json")
    write(DEST / "plan.json", plan, frozen=True)
    print(sha(DEST / "plan.json"))


if __name__ == "__main__":
    prepare()
