"""Select paired original examples without inspecting any model output."""

import json
import os
import random
import re
from pathlib import Path

from data import read, save, sha

ROOT = Path(os.environ["BOUNDARY"])
SOURCE = Path(os.environ["SOURCE_SPLIT"])
SEEDS = (42, 137)
ARMS = ("regular", "boundary")
BATCH = 12
EPOCHS = 6
LR = 1e-6
DRAWS = {"train": 4, "eval": 16}
# Review by problem statement only. Some require nonunique or numeric-tolerance grading.
EXCLUDE = {
    "train3616",
    "train3240",  # first constraint is on a product or a different variable
    "train4487",
    "train3928",
    "train1553",
    "train565",
    "train3079",
    "train2433",
    "train4084",
    "train2780",  # multiple solutions
    "train2504",
    "test98",  # floats
    "train3406",  # ambiguous formula formatting
    "train1376",  # extra input/output demonstration inside statement
}
# Avoid upper endpoints among the regular cases.
UPPER = {
    "train3252": 3000,
    "train3840": 10,
    "train3259": 100,
    "train3925": 100,
    "train3745": 100,
    "train4073": 15,
    "test43": 52,
}


def pair(row):
    parts = re.split(r"(?im)^Examples?[ \t]*:?[ \t]*$", row["prompt"])
    if len(parts) != 2 or row["id"] in EXCLUDE:
        return
    body = parts[0].strip()
    if re.search(r"(?i)\b(?:examples?|samples?)\b|<image>|\[image\]|<img", body):
        return
    constraints = body.partition("Constraints")[2].split("Input")[0]
    c = (
        re.sub(r"[\s*]", "", constraints)
        .replace("\\leq", "≤")
        .replace("\\le", "≤")
        .replace("≦", "≤")
    )
    if not re.match("^[012]≤", c):
        return
    lower = int(c[0])
    edge = []
    regular = []
    for i, (x, _) in enumerate(row["examples"]):
        first = x.split()[0]
        if not first.isdigit() or len(first) > 17:
            continue
        v = int(first)
        if v == lower:
            edge.append(i)
        if lower + 2 <= v < UPPER.get(row["id"], 10001):
            regular.append(i)
    if not edge or not regular:
        return
    a, b = regular[0], edge[0]
    order = [a, b] + [i for i in range(len(row["examples"])) if i not in (a, b)]
    return dict(
        id=row["id"],
        prompt=body,
        lower=lower,
        indices=order,
        tests=[row["examples"][i] for i in order],
    )


def dataset():
    result = {"train": [], "eval": []}
    for split in ("formation", "eval", "pilot"):
        for row in read(SOURCE / f"code_{split}.jsonl"):
            item = pair(row)
            if item:
                result["train" if split == "formation" else "eval"].append(
                    dict(item, source=split)
                )
    # Reviewed original sample pairs outside all five existing split manifests.
    unused = [
        275,
        439,
        473,
        534,
        664,
        769,
        963,
        980,
        1608,
        1752,
        1794,
        1848,
        1868,
        2198,
        2251,
        2366,
        2490,
        2738,
        2821,
        2843,
        3086,
        3252,
        3366,
        3840,
        4421,
    ]
    raw = json.loads(Path("data/upstream/cure/CodeContests_train.json").read_bytes())
    for i in unused:
        q = raw[i]
        ex = list(zip(q["example_input"], q["example_output"], strict=True))
        item = pair(dict(id=f"train{i}", prompt=q["question"], examples=ex))
        assert item and all(x.strip() and y.strip() for x, y in ex)
        result["eval"].append(dict(item, source="unused"))
    all_rows = result["train"] + result["eval"]
    assert len({r["id"] for r in all_rows}) == len(all_rows)
    assert len(
        {re.sub(r"\d+", "#", "".join(r["prompt"].lower().split())) for r in all_rows}
    ) == len(all_rows)
    for r in all_rows:
        assert len({tuple(x.split()) for x, y in r["tests"]}) == len(r["tests"])
    assert {r["source"] for r in result["eval"]} == {"unused", "eval", "pilot"}
    return result


def load(split):
    path = ROOT / f"{split}.json"
    assert sha(path) == json.loads((ROOT / "plan.json").read_text())["hashes"][split]
    return json.loads(path.read_text())


def schedule(seed, epochs=None):
    qs = [dict(id=r["id"], prompt=r["prompt"], examples=[]) for r in load("train")]
    if epochs is None:
        plan = json.loads((ROOT / "plan.json").read_text())
        epochs = plan["epochs"]
        assert plan["batch"] == BATCH
        if "steps" in plan:
            assert len(qs) * epochs == plan["steps"] * BATCH
    assert len(qs) >= BATCH and len(qs) * epochs % BATCH == 0
    assert len({q["id"] for q in qs}) == len(qs)
    order = []
    for i in range(epochs):
        rng = random.Random(seed + i)
        epoch = rng.sample(qs, len(qs))
        # A batch can straddle two epochs. Keep every prompt unique in that batch.
        remainder = len(order) % BATCH
        if remainder:
            tail = {q["id"] for q in order[-remainder:]}
            while any(q["id"] in tail for q in epoch[: BATCH - remainder]):
                epoch = rng.sample(qs, len(qs))
        order.extend(epoch)
    return order


if __name__ == "__main__":
    result = dataset()
    print({k: len(v) for k, v in result.items()})
    for split, rows in result.items():
        print(split, [r["id"] for r in rows])
        print("independent additional cases", sum(len(r["tests"]) > 2 for r in rows))
    if os.getenv("FREEZE") == "1":
        assert len(result["train"]) % BATCH == 0
        ROOT.mkdir(exist_ok=False)
        for split, rows in result.items():
            save(ROOT / f"{split}.json", rows)
        save(
            ROOT / "plan.json",
            dict(
                hashes={s: sha(ROOT / f"{s}.json") for s in result},
                seeds=SEEDS,
                arms=ARMS,
                lr=LR,
                epochs=EPOCHS,
                batch=BATCH,
                draws=DRAWS,
                answers=4,
                model="Qwen3-1.7B",
                temperature=0.75,
                limit=2048,
                primary="eval (regular pass - boundary pass) in regular arm minus boundary arm, all generations; positive predicts transfer",
                secondary="both pass, all original examples pass, training gap; paired 95% bootstrap over questions, 5000 draws, by seed",
            ),
        )
