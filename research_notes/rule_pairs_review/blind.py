"""Construct an unlabeled review set from the archived test results."""

import json
import os
import re
import random
import hashlib
from pathlib import Path

root = Path(os.environ["OUT"])


def read(p):
    return [json.loads(line) for line in p.open()]


def code(r):
    s = r["response"]
    blocks = re.findall(r"`{3}(?:python3?|py)?[ \t]*\n(.*?)`{3}", s, re.I | re.S)
    return (blocks[0] if len(blocks) == 1 else s).strip()


def digest(x):
    return hashlib.sha256(json.dumps(x, sort_keys=True).encode()).hexdigest()


def build():
    folder = root / "evaluation"
    groups = {}
    original = {q["id"]: q for q in read(root / "original.jsonl")}
    for name, step in json.loads((folder / "complete.json").read_text()):
        d = folder / f"{name}-{step}"
        rows = {r["id"]: r for f in sorted(d.glob("part-*.jsonl")) for r in read(f)}
        assert len(rows) == 368
        keys = []
        for p in read(root / "eval.jsonl"):
            k = p["id"]
            pair = [rows[f"{k}-{i}"] for i in range(2)]
            if not all(
                r["W"]
                and r["tests"][1] != "pass"
                and any(z != "pass" for z in r["tests"][2:])
                for r in pair
            ):
                continue
            keys.append(k)
            orig = original[k]
            seen = {tuple(x.split()) for x, y in orig["examples"]}
            extra = []
            for x, y in orig["hidden"]:
                if tuple(x.split()) not in seen:
                    extra.append([x, y])
                    seen.add(tuple(x.split()))
            assert all(len(r["tests"]) == len(extra) + 2 for r in pair)
            item = dict(
                body=p["body"],
                pair=p["pair"],
                programs=list(map(code, pair)),
                extra=extra,
            )
            h = digest(item)
            groups.setdefault(h, (item, []))[1].append([name, step, k])
        assert (
            keys == json.loads((d / "summary.json").read_text())["needs_blind_review"]
        )
    return groups


if __name__ == "__main__":
    g = build()
    keys = sorted(g)
    random.Random(750631).shuffle(keys)
    out = Path("/tmp/pairs-blind")
    out.mkdir(exist_ok=True)
    for i, h in enumerate(keys):
        (out / f"{i:03}.json").write_text(json.dumps(g[h][0]))
    print(len(keys), sum(len(g[h][1]) for h in keys))
