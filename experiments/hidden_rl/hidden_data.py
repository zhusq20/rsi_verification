"""Freeze hidden-only questions and tests separately. The trainer only reads questions."""

import json
import os
import random
import re
from collections import Counter
from pathlib import Path

from rule_pairs import norm

from data import OUT, read, save, sha

SEED = 42
ARMS = ("single", "eight")
SIZE = 512
STEPS = 800
CHECKS = (100, 200, 300, 400, 500, 600, 700, 800)
SOURCE = Path(os.environ["SOURCE_SPLIT"])


def select(r):
    if r["id"] in {"test65", "test114", "test206"}:
        return "known_multiple"
    parts = re.split(r"(?im)^Examples?[ \t]*:?[ \t]*$", r["prompt"])
    if len(parts) != 2:
        return "layout"
    body, tail = parts
    body = body.strip()
    if re.search(r"(?i)\b(?:examples?|samples?)\b|<image>|\[image\]|<img", body):
        return "reference"
    fields = re.split(r"(?im)^(Input|Output)[ \t]*:?[ \t]*$", tail)
    samples = [(norm(x), norm(y)) for x, y in r["examples"]]
    if (
        fields[0].strip()
        or [x.lower() for x in fields[1::2]] != ["input", "output"] * len(samples)
        or Counter(zip(map(norm, fields[2::4]), map(norm, fields[4::4])))
        != Counter(samples)
    ):
        return "ambiguous"
    if re.search(
        r"(?i)\b(?:any|arbitrary|case.insensitive|decimal|tolerance|rounding|floating|one of|instead of|several|acceptable|equally|possible permutation|construct(?:ed)?|permutation that)\b",
        body.split("\nOutput")[-1],
    ):
        return "ambiguous_output"
    if any(re.search(r"\d\.\d", y) for x, y in r["examples"] + r["hidden"]):
        return "float"
    tests = r["hidden"]
    if len(tests) != 10 or len({norm(x) for x, y in tests + samples}) != len(
        tests
    ) + len(samples):
        return "duplicates"
    if any(len(norm(x)) > 2 and norm(x) in norm(body) for x, y in tests + samples):
        return "input_in_body"
    if len({norm(y) for x, y in tests}) < 2:
        return "no_contrast"
    return dict(id=r["id"], prompt=body)


def order():
    meta = json.loads((OUT / "settings.json").read_text())
    for name in ("train.jsonl", "order.json"):
        assert sha(OUT / name) == meta["hashes"][name]
    by = {r["id"]: dict(**r, examples=[]) for r in read(OUT / "train.jsonl")}
    ids = json.loads((OUT / "order.json").read_text())
    assert len(ids) == 32 * STEPS and len(by) == SIZE
    for i in range(0, len(ids), SIZE):
        assert set(ids[i : i + SIZE]) == set(by)
    return [by[k] for k in ids]


def prepare(freeze=False):
    rng = random.Random(62425)
    seen = set()
    sets = {}
    counts = {}
    for name, split in [("eval", "eval"), ("train", "formation")]:
        stats = Counter()
        rows = []
        for r in read(SOURCE / f"code_{split}.jsonl"):
            q = select(r)
            if isinstance(q, str):
                stats[q] += 1
                continue
            key = re.sub(r"\d+", "#", re.sub(r"\s+", "", q["prompt"].lower()))
            if key in seen:
                stats["duplicate_body"] += 1
                continue
            seen.add(key)
            cases = r["hidden"].copy()
            rng.shuffle(cases)
            rows.append((q, dict(id=q["id"], tests=cases, extra=r["examples"])))
        rng.shuffle(rows)
        counts[name] = dict(stats, passed=len(rows))
        print(name, counts[name])
        sets[name] = rows
    if not freeze:
        return
    assert len(sets["train"]) >= SIZE
    # Replace reviewed exclusions in place to preserve all other question and test assignments.
    excluded = {
        "worked_body": ["train1988", "train1916", "train2724"],
        "output_review": ["train1989", "train3983", "train3928", "train1355"],
    }
    skip = set(sum(excluded.values(), []))
    reserve = iter(pair for pair in sets["train"][SIZE:] if pair[0]["id"] not in skip)
    selected = sets["train"][:SIZE]
    replacements = {}
    for i, (q, _) in enumerate(selected):
        if q["id"] in skip:
            selected[i] = next(reserve)
            replacements[q["id"]] = selected[i][0]["id"]
    assert set(replacements) == skip
    sets["train"] = selected
    plan = json.loads((Path(os.environ["PAIRS"]) / "settings.json").read_text())
    for k, h in plan["weights"].items():
        assert sha(Path(os.environ["MODEL"]) / k) == h
    OUT.mkdir(parents=True, exist_ok=False)
    for name, rows in sets.items():
        for i, suffix in enumerate(["", "-tests"]):
            (OUT / (name + suffix + ".jsonl")).write_text(
                "".join(json.dumps(pair[i], ensure_ascii=False) + "\n" for pair in rows)
            )
    indices = []
    for epoch in range(STEPS * 32 // SIZE):
        batch = [q["id"] for q, r in sets["train"]]
        random.Random(SEED + epoch).shuffle(batch)
        indices.extend(batch)
    save(OUT / "order.json", indices)
    hashes = {p.name: sha(p) for p in OUT.glob("*.json*")}
    save(
        OUT / "settings.json",
        dict(
            arms=ARMS,
            seed=SEED,
            steps=STEPS,
            train=SIZE,
            eval=len(sets["eval"]),
            epochs=STEPS * 32 // SIZE,
            checks=CHECKS,
            hashes=hashes,
            weights=plan["weights"],
            eligibility=counts,
            excluded=excluded,
            replacements=replacements,
        ),
    )
    order()


if __name__ == "__main__":
    import sys

    prepare("--freeze" in sys.argv)
