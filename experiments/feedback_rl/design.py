"""Randomization shared by the projection pilot and the switching experiment."""

import json
import os
import random
from pathlib import Path

from hidden_data import OUT, read, sha

ROOT = Path(os.environ["STUDY"])
LOCAL = Path("/dev/shm") / ROOT.name
SEEDS = (42, 137)
VISITS = 4
MID = 400
LAST = 800
BUDGET = 0.04
SIGMA = 1.0
LR = 0.001
MODES = ("limited", "clean", "null")
BATCHES = (32, 128, 512)
RANKS = (1, 4, 16)


def dump(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=1, allow_nan=False))
    tmp.replace(path)


def questions(split):
    path = OUT / f"{split}.jsonl"
    assert (
        sha(path)
        == json.loads((OUT / "settings.json").read_text())["hashes"][path.name]
    )
    return {q["id"]: dict(**q, examples=[]) for q in read(path)}


def assignment(seed):
    return json.loads((ROOT / str(seed) / "assignment.json").read_text())


def sequence(seed):
    by = questions("train")
    ids = json.loads((ROOT / str(seed) / "order.json").read_text())
    assert len(ids) == LAST * 32
    assert all(set(ids[i : i + 512]) == set(by) for i in range(0, len(ids), 512))
    return [by[i] for i in ids]


def prepare():
    meta = json.loads((OUT / "settings.json").read_text())
    for directory, key in ((OUT, "hashes"), (Path(os.environ["MODEL"]), "weights")):
        for name, h in meta[key].items():
            assert sha(directory / name) == h
    train, new = questions("train"), questions("eval")
    assert not train.keys() & new.keys() and (len(train), len(new)) == (512, 93)
    ROOT.mkdir(exist_ok=False)
    LOCAL.mkdir(exist_ok=False)
    dump(
        ROOT / "plan.json",
        dict(
            source=str(OUT),
            data=meta["hashes"],
            weights=meta["weights"],
            seeds=SEEDS,
            paid_pair=[1, 2],
            audit=[9, 10],
            strict=list(range(1, 11)),
            draws=16,
            p2=dict(mid=MID, last=LAST, batch=32, lr=1e-6, dp=2),
            p1=dict(
                visits=VISITS,
                batches=BATCHES,
                ranks=RANKS,
                controls=MODES,
                sigma=SIGMA,
                budget=BUDGET,
                lr=LR,
            ),
        ),
    )
    for seed in SEEDS:
        folder = ROOT / str(seed)
        folder.mkdir()
        order = []
        for i in range(LAST // 16):
            ids = list(train)
            random.Random(seed + i).shuffle(ids)
            order.extend(ids)
        if seed == 42:
            assert order == json.loads((OUT / "order.json").read_text())
        dump(folder / "order.json", order)
        coin = random.Random(410000 + seed)
        paid = {q: coin.randrange(2) for q in [*train, *new]}
        switch = random.Random(820000 + seed).sample(list(train), 256)
        dump(folder / "assignment.json", dict(paid=paid, switch=switch))
        print(seed, sum(paid[q] for q in train), len(switch), len(sequence(seed)))


if __name__ == "__main__":
    prepare()
