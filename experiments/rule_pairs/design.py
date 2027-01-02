"""Freeze balanced exposures before drawing any training responses."""

import hashlib
import json
import os
import random
import re
from collections import Counter, defaultdict
from pathlib import Path
from rule_pairs import norm, screen

OUT = Path(os.environ["OUT"])
SEED = 42
ARMS = ("matched", "independent")
STEPS = 400
CHECKS = (100, 200, 300, 400)


def readfile(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def sha(path):
    with path.open("rb") as f:
        h = hashlib.sha256()
        for block in iter(lambda: f.read(4 << 20), b""):
            h.update(block)
        return h.hexdigest()


def freeze(name, rows):
    path = OUT / name
    body = "".join(json.dumps(q, ensure_ascii=False) + "\n" for q in rows)
    if path.exists():
        assert path.read_text() == body, name
    else:
        path.write_text(body)
    return sha(path)


def eligible(q):
    status, ij = screen(q)
    if not ij:
        return status, None
    body = re.split(r"(?im)^Examples?[ \t]*:?[ \t]*$", q["prompt"])[0].strip()
    cases = q["examples"] + q["hidden"]
    if len({norm(x) for x, y in cases}) != len({(norm(x), norm(y)) for x, y in cases}):
        return "conflicting_outputs", None
    if any(re.search(r"\d\.\d", y) for x, y in cases):
        return "decimal", None
    if re.search(
        r"(?i)\b(?:any|arbitrary|case.insensitive|decimal|tolerance|rounding|floating|one of|instead of|several|acceptable|equally)\b",
        body.split("\nOutput")[-1],
    ):
        return "possible_output_variation", None
    if any(len(norm(x)) > 2 and norm(x) in norm(body) for x, y in q["examples"]):
        return "possible_input_in_body", None
    pair = [q["examples"][i] for i in ij]
    assert norm(pair[0][0]) != norm(pair[1][0]) and norm(pair[0][1]) != norm(pair[1][1])
    return "candidate", dict(id=q["id"], body=body, pair=pair)


def present(q, show, pay):
    x, y = q["pair"][show]
    return dict(
        id=q["id"],
        show=show,
        pay=pay,
        prompt=q["body"]
        + "\n\nExample\n\nInput\n\n"
        + x.strip("\r\n")
        + "\n\nOutput\n\n"
        + y.strip("\r\n"),
        examples=[q["pair"][pay]],
        hidden=[],
    )


def order(ids, seed=SEED):
    rng = random.Random(seed)
    visits = defaultdict(list)
    result = []
    for epoch in range(32):
        seq = rng.sample(ids, len(ids))
        # 400 mod 32 = 16. Keep the batch straddling epochs duplicate free.
        if epoch % 2:
            prev = {q["id"] for q in result[-16:]}
            while prev.intersection(seq[:16]):
                rng.shuffle(seq)
        for key in seq:
            if not visits[key]:
                visits[key] = rng.sample([(0, 0), (0, 1), (1, 0), (1, 1)], 4)
            show, other = visits[key].pop()
            result.append(dict(id=key, show=show, matched=show, independent=other))
    verify(result, ids)
    return result


def verify(schedule, ids):
    assert len(set(ids)) == 400 and len(schedule) == STEPS * 32
    for i in range(0, len(schedule), 32):
        assert len({x["id"] for x in schedule[i : i + 32]}) == 32
    for i in range(0, len(schedule), 1600):
        block = schedule[i : i + 1600]
        assert all(q["show"] == q["matched"] for q in block)
        assert Counter(
            (q["id"], q["show"], q["independent"]) for q in block
        ) == Counter((key, a, b) for key in ids for a in range(2) for b in range(2))


def load(arm):
    assert arm in ARMS
    settings = json.loads((OUT / "settings.json").read_text())
    for name in ("train.jsonl", "schedule.jsonl"):
        assert sha(OUT / name) == settings["files"][name]
    pool = {q["id"]: q for q in readfile(OUT / "train.jsonl")}
    schedule = readfile(OUT / "schedule.jsonl")
    verify(schedule, list(pool))
    return [present(pool[v["id"]], v["show"], v[arm]) for v in schedule]


def prepare():
    from tokenizers import Tokenizer

    tok = Tokenizer.from_file(os.environ["MODEL"] + "/tokenizer.json")
    OUT.mkdir(parents=True, exist_ok=True)
    files = {}
    summary = {}
    seen = set()
    for split in ("eval", "pilot", "formation"):
        tasks = readfile(Path(os.environ["SOURCE_SPLIT"]) / f"code_{split}.jsonl")
        if split == "eval":
            files["original.jsonl"] = freeze("original.jsonl", tasks)
        selected = []
        counts = Counter()
        for q in tasks:
            status, p = eligible(q)
            if p:
                sig = re.sub(r"\d+", "#", re.sub(r"\s+", "", p["body"].lower()))
                if sig in seen:
                    status = "duplicate_body"
                elif any(
                    len(tok.encode(present(p, i, i)["prompt"]).ids) > 1900
                    for i in (0, 1)
                ):
                    status = "too_long"
                else:
                    seen.add(sig)
                    selected.append(p)
            counts[status] += 1
        if split == "formation":
            selected = random.Random(SEED).sample(selected, 400)
            schedule = order([q["id"] for q in selected])
            files["schedule.jsonl"] = freeze("schedule.jsonl", schedule)
            name = "train.jsonl"
        else:
            name = split + ".jsonl"
        files[name] = freeze(name, selected)
        summary[split] = dict(counts=counts, selected=len(selected))
    settings = dict(
        seed=SEED,
        steps=STEPS,
        arms=ARMS,
        checkpoints=CHECKS,
        files=files,
        screen=summary,
        weights={
            p.name: sha(p)
            for p in sorted(Path(os.environ["MODEL"]).glob("*.safetensors"))
        },
    )
    assert len(settings["weights"]) == 2
    freeze("settings.json", [settings])
    print(json.dumps(settings, indent=2))


if __name__ == "__main__":
    prepare()
