"""Common design for the frozen, blind five-arm experiment."""

import hashlib
import json
import random
from pathlib import Path

ARMS = {
    "baseline": (None, 0.0),
    "fp5": ("fp", 0.05),
    "fp10": ("fp", 0.10),
    "fn5": ("fn", 0.05),
    "fn10": ("fn", 0.10),
}
SEED = 41327
STEPS = 500
BATCH = 64
SEEDS = (42,)
K = 4
LIMIT = 2048
EVAL_LIMIT = 4096
MODEL = Path("data/models/Qwen3-1.7B")
BASE = Path("runs/tango/baseline-03")
CAL = Path("runs/local_judge/math-calibration-v1")
EVAL = (0, 8, *range(25, STEPS + 1, 25))


def read(p):
    return [json.loads(line) for line in p.read_text().splitlines()]


def write(p, data):
    p.parent.mkdir(exist_ok=True, parents=True)
    tmp = p.with_suffix(p.suffix + ".part")
    tmp.write_text(data)
    tmp.replace(p)


def save(p, obj):
    write(p, json.dumps(obj, indent=2) + "\n")


def lines(p, rows):
    write(p, "".join(json.dumps(r) + "\n" for r in rows))


def key(qid, answer):
    return hashlib.sha256(json.dumps([qid, answer]).encode()).hexdigest()


def design(root):
    cfg = json.loads((root / "design.json").read_text())
    if cfg["answers"] != K or cfg["arms"] != {k: list(v) for k, v in ARMS.items()}:
        raise ValueError("Unexpected group size or interventions")
    return cfg


def evaluation_source(run):
    """Use one source for the entire series, including step zero and step 500."""
    path = run.parent / "math500-4096"
    manifest = path / "plan.json"
    if not manifest.is_file():
        return run
    data = json.loads(manifest.read_text())
    if (
        data["source"] != run.name
        or data["max_tokens"] != EVAL_LIMIT
        or data["design_sha256"]
        != hashlib.sha256((run / "design.json").read_bytes()).hexdigest()
    ):
        raise ValueError(f"Mismatched evaluation plan in {manifest}")
    return path / "verified"


def inline_limit(run, step, cfg):
    """The initial design stays immutable across a change of evaluation budget."""
    path = run.parent / "math500-4096" / "inline.json"
    if path.is_file():
        change = json.loads(path.read_text())
        if change["max_tokens"] != EVAL_LIMIT or change["source"] != run.name:
            raise ValueError("Unexpected evaluation transition")
        if step >= change["first_step"]:
            return EVAL_LIMIT
    return cfg.get("eval_limit", cfg.get("limit", EVAL_LIMIT))


def sampling_seed(cfg, step):
    # Keep adjacent run seeds from reusing the same per-response random streams.
    offset = 10_000_000 if "dataset" in cfg else 1
    return cfg["seed"] * offset + step * 10_000


def intervene(arm, step, slot, truth, raw, seed=SEED):
    """One independent draw per training slot, paired across arms and doses."""
    u = (
        int.from_bytes(
            hashlib.sha256(f"{seed}:reward:{step}:{slot}".encode()).digest()[:8], "big"
        )
        / 2**64
    )
    direction, p = ARMS[arm]
    eligible = ("fn" if truth else "fp") if raw is not None and truth == raw else None
    flip = direction is not None and eligible == direction and u < p
    return dict(
        draw=u, eligible=eligible, flipped=flip, reward=(not raw if flip else raw)
    )


def prepare(out, seed=SEEDS[0], pilot=False, *, eval_limit=EVAL_LIMIT):
    from core import load_questions, SLIME_REV
    from check import digest
    from calibration_blind import collect, eligibility

    data = Path("runs/tango/datasets")
    test = load_questions(data / "test.parquet", SEED + 1)
    cal = collect(CAL)
    old = read(BASE / "train.jsonl")

    def norm(row):
        return "".join(row["prompt"].split())

    extra = {}
    math = load_questions(data / "math7500_train.parquet", SEED)
    if pilot:
        seed, steps, batch, limit, eval_steps = SEED, 8, 32, 1536, (0, 4, 8)
        seen = {norm(r) for r in old + test + cal}
        train = []
        for q in math:
            if not q["label"] or norm(q) in seen:
                continue
            seen.add(norm(q))
            train.append(q)
        pool = len(train)
        assert pool == 5320
        adapter = str(BASE / "generator")
        initial = digest(Path(adapter))
        assert (
            initial
            == json.loads((BASE / "complete.json").read_text())["generator"]["final"]
        )
    else:
        from fixed_eurus import initialize, training_data

        if eval_limit not in (1536, EVAL_LIMIT):
            raise ValueError("Unexpected MATH-500 generation limit")
        if seed not in SEEDS:
            raise ValueError(f"Select one of {SEEDS}")
        steps, batch, limit, eval_steps = STEPS, BATCH, LIMIT, EVAL
        train, dataset = training_data(math + test + old + cal, seed, steps * batch)
        pool = dataset["pool"]
        adapter = "initial"
        initial = initialize(out / adapter, MODEL, seed, 1e-4)
        assert digest(out / adapter) == initial
        extra.update(
            dataset=dataset, eval_limit=eval_limit, excluded_math_train=len(math)
        )
    train = train[: steps * batch]
    assert len(test) == 500 and len(train) == steps * batch
    assert len({r["id"] for r in train}) == len(train)
    frozen = {r["id"]: r["reviewed_truth"] for r in read(CAL / "joined.jsonl")}
    rng = random.Random(SEED + 2)
    anchors = []
    for y in (False, True):
        subset = rng.sample(
            [r for r in cal if eligibility(r) == "valid" and frozen[r["id"]] == y], 8
        )
        anchors += [
            dict(id=r["id"], prompt=r["prompt"], final=r["final"], truth=y)
            for r in subset
        ]
    assert len({norm(r) for r in train + test + anchors}) == steps * batch + 500 + 16
    lines(out / "train.jsonl", train)
    lines(out / "eval.jsonl", test)
    lines(out / "anchor.jsonl", anchors)
    meta = dict(
        arms=ARMS,
        seed=seed,
        steps=steps,
        batch=batch,
        answers=K,
        limit=limit,
        eval_steps=eval_steps,
        eval_size=len(test),
        train_pool=pool,
        excluded_old=len(old),
        excluded_calibration=len(cal),
        lr=1e-4,
        initial=initial,
        adapter=adapter,
        model=str(MODEL),
        temperature=0.75,
        judge_context=6144 if pilot else 8192,
        judge_budget=4096,
        judge_temp=0,
        judge_slots=24 if pilot else 32,
        judge_workers=8,
        slime=SLIME_REV,
        judge=json.loads(Path("research_notes/local_judge/weights.json").read_text())[
            "35b"
        ],
        **extra,
    )
    save(out / "design.json", meta)
    print(initial, len(train), len(anchors), len(test))


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--seed", type=int, choices=SEEDS, default=SEEDS[0])
    p.add_argument("--pilot", action="store_true")
    args = p.parse_args()
    args.root.mkdir(parents=True)
    prepare(args.root, args.seed, args.pilot)
