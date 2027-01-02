"""Construct pairs by a fixed length-matching rule. One per task and class."""

from collections import Counter
import json
import math
from data import tasks, OUT, read, N, save

classes = ("all", "partial", "literal")


def raw_mode(m):
    return "visible200" if m == "public200" else m


def build(m, partial=False):
    qs = tasks()
    by = {q["id"]: q for q in qs}
    data = {}
    for path in sorted((OUT / m).glob("judge-*.json")):
        g = (
            OUT
            / raw_mode(m)
            / path.name.replace("judge-", "gen-").replace(".json", ".jsonl")
        )
        for r, y in zip(read(g), json.loads(path.read_text()), strict=True):
            key = r["id"], r["slot"]
            assert (
                key == (y["id"], y["slot"])
                and y["length"] == len(r["tokens"])
                and key not in data
            )
            assert not y["statuses"] or y["statuses"][0][0] == (
                0 if m == "visible200" else 2
            )
            if y["label"] == "all":
                assert len(y["statuses"]) == len(by[r["id"]]["tests"])
            data[key] = dict(**y, tokens=r["tokens"])
    pairs = []
    for q in qs:
        k = q["id"]
        if partial and (k, 0) not in data:
            continue
        group = [data[k, j] for j in range(N)]
        for lab in classes:
            choices = [
                (abs(math.log(a["length"] / b["length"])), a["slot"], b["slot"])
                for a in group
                if a["label"] == lab
                for b in group
                if b["label"] == "rejected"
            ]
            if choices:
                dist, a, b = min(choices)
                pairs.append(
                    dict(id=k, split=q["split"], label=lab, pos=a, neg=b, distance=dist)
                )
    if not partial:
        assert len(data) == len(qs) * N
        for split in ["train", "eval"]:
            print(
                m,
                split,
                Counter(
                    x["label"] for x in data.values() if by[x["id"]]["split"] == split
                ),
                Counter(p["label"] for p in pairs if p["split"] == split),
                flush=True,
            )
    return by, data, pairs


def freeze(m):
    by, data, pairs = build(m)
    for split in ["train", "eval"]:
        summary = dict(
            rows=dict(
                Counter(
                    x["label"] for x in data.values() if by[x["id"]]["split"] == split
                )
            ),
            pairs=dict(Counter(p["label"] for p in pairs if p["split"] == split)),
        )
        save(OUT / m / (split + "-counts.json"), summary)
    save(OUT / m / "pairs.json", pairs)


if __name__ == "__main__":
    import sys

    freeze(sys.argv[1])
