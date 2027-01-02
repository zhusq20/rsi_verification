"""Frozen expanded test suite. No training, no test selection by trained performance."""

import json
import os
import random
import sys
from pathlib import Path
from pairs import ROOT, load, save, sha, SEEDS, ARMS

DEST = Path(os.environ.get("EXPANDED", ROOT / "expanded"))
K = 16
WIDTH = 8
# Special judge, ambiguous formatting or explicitly case-insensitive output.
EXCLUDED = {
    "233/A",
    "1015/B",
    "832/A",
    "841/A",
    "868/B",
    "868/C",
    "922/C",
    "839/B",
    "526/A",
    "87/C",
}
MODELS = [(s, a) for s in SEEDS for a in ARMS]


def freeze(src):
    from transformers import AutoTokenizer
    from rollout import prompt

    tok = AutoTokenizer.from_pretrained(os.environ["MODEL"])
    old = load("train") + load("eval")
    cand = json.loads(Path(src).read_text())
    rows = []
    for q in cand:
        if q["cf_id"] in EXCLUDED:
            continue
        q["prompt_len"] = len(prompt(tok, dict(prompt=q["prompt"], examples=[])))
        if q["prompt_len"] > 2048:
            continue
        tests = q["tests"]
        assert (
            len(set(q["indices"]))
            == len(tests)
            == len({tuple(x.split()) for x, y in tests})
            == 8
        )
        assert int(tests[1][0].split()[0]) == q["lower"] in (0, 1, 2)
        assert q["lower"] + 2 <= int(tests[0][0].split()[0]) < q["cap"]
        rows.append(q)
    assert len({q["id"] for q in old + rows}) == len(old) + len(rows)
    random.Random(1227).shuffle(rows)
    DEST.mkdir(parents=True, exist_ok=True)
    path = DEST / "items.json"
    assert not path.exists()
    save(path, rows)
    save(
        DEST / "plan.json",
        dict(
            items=sha(path),
            old={s: sha(ROOT / f"{s}.json") for s in ("train", "eval")},
            n=len(rows),
            draws=K,
            models=MODELS,
            policy="Frozen 400-step policies, shared sampling numbers across arms, 16 generations per model per question.",
            calibration="Base Qwen3-1.7B all 8 official cases passed in 0, 1-7 or 8-16 draws. Evaluate every eligible new item. Require over 100 new frontier items, add an independent batch if necessary.",
            primary="New questions. Difference of regular-pass minus minimum-pass contrasts between policies, all samples. Check sign across seeds. Bootstrap whole questions, by band, 5000 replicates.",
            secondary="Excess false rewards on 4 extra official cases. Original integer format and prior test set reported separately.",
        ),
    )
    print("FROZEN", len(rows), max(q["prompt_len"] for q in rows))


def dataset():
    plan = json.loads((DEST / "plan.json").read_text())
    path = DEST / "items.json"
    assert sha(path) == plan["items"] and plan["draws"] == K
    return json.loads(path.read_text())


def jobs(rows, stage, gpu):
    if stage == "base":
        root, offset, rank, stride = DEST / "base", 96000000, gpu, 8
    else:
        assert stage == "trained"
        s, a = MODELS[gpu // 2]
        root, offset, rank, stride = DEST / str(s) / a, s * 1000000 + 200000, gpu % 2, 2
    group = rows[rank::stride]
    for i in range(0, len(group), WIDTH):
        batch = group[i : i + WIDTH]
        yield root / f"sample-{rank}-{i}.jsonl", batch, offset + rank * 30000 + i * K


def check(rows, batch, start):
    assert len(rows) == len(batch) * K
    for j, r in enumerate(rows):
        assert (r["id"], r["slot"], r["seed"]) == (
            batch[j // K]["id"],
            j % K,
            start + j,
        )


if __name__ == "__main__":
    freeze(sys.argv[1])
