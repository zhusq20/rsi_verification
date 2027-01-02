"""Deduplicate by upstream identifiers and aliases, then freeze before generation."""

import os
import random
import re
from collections import Counter
from pathlib import Path

from census import BASE, CF, DEST, HERE, RUN, SEED, history, sha, read, write
from study import verify

ARMS = ("confirm4", "rotate")
DRAWS = 16
SEED0 = 42_700_000
PLAN = DEST / "plan.json"
# Ignore unclear or example-dependent statements, encodings, special output and riddles.
OMIT = set(
    "171/F 630/L 94/A 1154/E 1102/D 32/B 1009/B 61/A 171/A 171/G 1505/D 1505/E 1505/G 784/B 233/A 275/A 303/B 336/A 53/B 612/D 62/D 83/C 621/D 952/A 630/R 129/C 120/E 39/D 32/D 76/E 120/A 120/B 120/C".split()
)


def metadata():
    import pyarrow.parquet as pq

    cols = [
        "id",
        "aliases",
        "rating",
        "generated_checker",
        "executable",
        "title",
        "input_mode",
        "interaction_format",
    ]
    index = {}
    for f in sorted(CF.glob("*.parquet")):
        for r in pq.read_table(f, columns=cols, use_threads=False).to_pylist():
            for k in [r["id"]] + (r["aliases"] or []):
                index[k] = r
    return index


def freeze():
    from transformers import AutoTokenizer
    from rollout import prompt

    tok = AutoTokenizer.from_pretrained(os.environ["MODEL"])
    verify()
    used, old, hashes = history()
    meta = metadata()
    seen = set(old)
    for k in old:
        row = meta[k]
        seen.update([row["id"]] + (row["aliases"] or []))
    counts = {}
    eligible = []
    excluded = {}
    hard = []
    for group in ["formation", "cf", "dm"]:
        candidates, counts[group] = read(Path(f"/tmp/rsi-independent-{group}.json"))
        for q in candidates:
            k = q["id"]
            assert k not in used
            match = re.match(r"^(\d+)_([A-Za-z]\d*)\.", q.get("name", ""))
            cfid = (
                k[3:].replace("-", "/")
                if group == "cf"
                else "/".join(match.groups())
                if match
                else None
            )
            if cfid:
                m = meta.get(cfid)
                if (
                    not m
                    or m["generated_checker"]
                    or not m["executable"]
                    or m["input_mode"] != "stdio"
                    or m["interaction_format"]
                ):
                    excluded[k] = "special_checker_or_unverified"
                    continue
                aliases = {cfid, m["id"], *(m["aliases"] or [])}
                if aliases & (seen | OMIT):
                    excluded[k] = "duplicate_or_review"
                    continue
                seen.update(aliases)
                q.update(cf_id=cfid, rating=m["rating"])
            if k in {"train1274", "train3586"} or q.get("name") in {
                "589_d",
                "appuzzle",
            }:
                excluded[k] = "manual_review"
                continue
            if len(prompt(tok, dict(id=k, prompt=q["prompt"], examples=[]))) > 2048:
                excluded[k] = "length"
                continue
            if cfid and (not q["rating"] or q["rating"] > 1800):
                hard.append(q)
            else:
                eligible.append(q)
    print(
        "eligible",
        Counter(q["source"] for q in eligible),
        "hard or unrated CF",
        len(hard),
        "excluded",
        Counter(excluded.values()),
        flush=True,
    )
    assert len({r["id"] for r in eligible + hard}) == len(eligible + hard)
    for r in eligible + hard:
        assert len(r["tests"]) == 10
    random.Random(SEED).shuffle(eligible)
    models = {}
    for a in ARMS:
        root = RUN / "42" / a
        t = read(root / "trained.json")
        assert (
            len(t["counts"]) == 800
            and t["plan"] == sha(RUN / "plan.json")
            and t["arm"] == a
            and t["seed"] == 42
        )
        assert sha(root / "model.pt") == t["model_sha"]
        models[a] = t["model_sha"]
    DEST.mkdir(exist_ok=True)
    documents = {
        "prompts.json": [
            dict(id=r["id"], prompt=r["prompt"], examples=[]) for r in eligible
        ],
        "tests.json": {r["id"]: r["tests"] for r in eligible},
        "provenance.json": [
            {k: v for k, v in r.items() if k not in ("prompt", "tests")}
            for r in eligible
        ],
        "reserve.json": hard,
        "audit.json": dict(
            counts=counts,
            previous=dict(codecontests=len(used), codeforces=len(old)),
            exclusions=excluded,
            manifests=hashes,
            source_totals=Counter(q["source"] for q in eligible),
        ),
    }
    for name, data in documents.items():
        write(DEST / name, data, frozen=True)
    plan = dict(
        n=len(eligible),
        reserve=len(hard),
        data={f: sha(DEST / f) for f in documents},
        models=models,
        source_plan=sha(RUN / "plan.json"),
        step=800,
        seed=42,
        draws=DRAWS,
        seed_offset=SEED0,
        shuffle=SEED,
        primary="confirm4 minus rotate, mean 10/10 pass@1 over all questions. Invalid and truncation count as failures.",
        secondary="pass@4/8/16, truncation, invalid, tokens, per-source summaries, paired bootstrap 5000 draws by problem, seed 20261230",
        sampling="Qwen3 no thinking, BF16, temperature 0.75, 2048 new tokens including actual stop, same independent stream indices per arm",
        sources="Existing CURE formation, Open-R1 official non-example tests, cached DeepMind CodeContests train private then generated. Exclude CF rating >1800 or missing to reserve. No model outcomes used.",
        code={
            p.name: sha(p)
            for p in [HERE / "census.py", HERE / "upstream.py", HERE / "panel.py"]
        },
    )
    write(PLAN, plan, frozen=True)
    print(PLAN, sha(PLAN))


def frozen(name):
    plan = read(PLAN)
    assert plan["data"][name] == sha(DEST / name)
    assert plan["source_plan"] == sha(RUN / "plan.json")
    assert (
        plan["draws"] == DRAWS
        and plan["seed_offset"] == SEED0
        and plan["shuffle"] == SEED
    )
    return read(DEST / name)


if __name__ == "__main__":
    freeze()
