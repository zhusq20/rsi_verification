"""Freeze inputs before drawing any candidates. No access to the repair or confirmation split."""

import os
import json
import hashlib
import random
from pathlib import Path

P = Path(os.environ["PAIRS"])
OUT = Path(os.environ["OUT"])
S = Path(os.environ["SOURCE_SPLIT"])
modes = ["visible200", "hidden200", "hidden0"]
N = 12


def read(p):
    return [json.loads(s) for s in p.read_text().splitlines()]


def save(p, x):
    tmp = p.with_suffix(".partial")
    tmp.write_text(json.dumps(x, ensure_ascii=False, indent=1) + "\n")
    tmp.replace(p)


def sha(p):
    h = hashlib.sha256()
    with p.open("rb") as f:
        for block in iter(lambda: f.read(2**22), b""):
            h.update(block)
    return h.hexdigest()


def prompt(q, mode):
    return dict(
        id=q["id"], prompt=q["visible" if mode == "visible200" else "body"], examples=[]
    )


def ckpt():
    return P / "matched/model-200.pt"


def prepare():
    cfg = json.loads((P / "settings.json").read_text())
    records = []
    excluded = {}
    rng = random.Random(29118)
    for part, raw in [("train", "formation"), ("eval", "eval")]:
        path = P / (part + ".jsonl")
        assert sha(path) == cfg["files"][path.name]
        original = {r["id"]: r for r in read(S / f"code_{raw}.jsonl")}
        for q in read(path):
            k = q["id"]
            if k in ("test65", "test206", "test114") or "<image>" in q["body"].lower():
                excluded[k] = "known construction or missing image"
                continue
            show = rng.randrange(2)
            pair = q["pair"]
            x, y = pair[show]
            visible = (
                q["body"]
                + "\n\nExample\n\nInput\n\n"
                + x.strip("\r\n")
                + "\n\nOutput\n\n"
                + y.strip("\r\n")
            )
            seen = {tuple(a.split()) for a, b in original[k]["examples"]}
            extra = []
            for a, b in original[k]["hidden"]:
                if tuple(a.split()) not in seen and a.strip():
                    seen.add(tuple(a.split()))
                    extra.append([a, b])
            rng.shuffle(extra)
            if len(extra) < 5:
                excluded[k] = "insufficient held-out tests"
                continue
            tests = [pair[show], pair[1 - show]] + extra
            records.append(
                dict(
                    id=k,
                    split=part,
                    body=q["body"],
                    visible=visible,
                    show=show,
                    tests=tests,
                )
            )
    assert len({q["id"] for q in records}) == len(records)
    assert len({q["body"] for q in records}) == len(records)
    OUT.mkdir(parents=True, exist_ok=False)
    for mode in modes:
        (OUT / mode).mkdir()
    (OUT / "tasks.jsonl").write_text("".join(json.dumps(q) + "\n" for q in records))
    save(
        OUT / "plan.json",
        dict(
            modes=modes,
            k=N,
            seed=29118,
            limit=2048,
            temperature=0.75,
            train=sum(r["split"] == "train" for r in records),
            eval=sum(r["split"] == "eval" for r in records),
            excluded=excluded,
            tasks=sha(OUT / "tasks.jsonl"),
            checkpoint=sha(ckpt()),
            model=cfg["weights"],
        ),
    )
    print((OUT / "plan.json").read_text())


def tasks():
    assert (
        sha(OUT / "tasks.jsonl") == json.loads((OUT / "plan.json").read_text())["tasks"]
    )
    return read(OUT / "tasks.jsonl")


if __name__ == "__main__":
    prepare()
