"""Frozen comparison. All models use the same questions, cases and sampling IDs."""

from pathlib import Path
import json
from design import OUT, STEPS, read, save, digest, load

HERE = Path(__file__).resolve().parent
SEEDS = (42, 142, 242)
ARMS = "EFAC"
DRAWS = 32
BATCH = 8
FIRST = 92800000
JOBS = {f"{s}-{a}": (s, a) for pair in ("EF", "AC") for s in SEEDS for a in pair}
METRICS = ("full", "audit", "truncated", "invalid", "timeout", "runtime")
CONTRASTS = ("E-F", "C-A", "E-A", "F-A", "C-E")
BOOT = 5000
RNG = 20261228


def folder(seed):
    return OUT.parent / ("tied-01" if seed == 42 else f"tied-01-s{seed}")


def model_id(seed, arm):
    root = folder(seed)
    assert (
        read(root / "plan.json")["seed"] == seed
        and read(root / "complete.json")["checked"]
    )
    path = root / arm
    assert read(path / "complete.json") == dict(arm=arm, step=STEPS)
    meta = digest(path / f"model-{STEPS}.json")
    assert read(path / f"verified-{STEPS}.json") == dict(meta=meta, arm=arm, step=STEPS)
    return meta


def settings():
    return dict(
        model="Qwen3-1.7B",
        step=STEPS,
        seeds=SEEDS,
        arms=ARMS,
        draws=DRAWS,
        batch=BATCH,
        first_seed=FIRST,
        temperature=0.75,
        limit=2048,
        primary="E-F full on all new questions",
        contrasts=CONTRASTS,
        metrics=METRICS,
        bootstrap=BOOT,
        bootstrap_seed=RNG,
        inference="Per question mean of three paired differences. Resample questions with all seeds and arms together. Positive if lower 95% percentile bound > 0. All other contrasts and metrics exploratory.",
        checkpoints={k: model_id(*v) for k, v in JOBS.items()},
    )


def frozen():
    assert digest(OUT / "plan.json") == (OUT / "plan.sha256").read_text().strip()
    plan = read(OUT / "plan.json")
    assert plan["settings"] == json.loads(json.dumps(settings()))
    qs = load("test")
    assert not load("audit") and len(qs) == plan["n"] == len({q["id"] for q in qs})
    return qs


def tasks(qs):
    for i in range(0, len(qs), BATCH):
        batch = [
            dict(id=q["id"], prompt=q["prompt"], examples=[]) for q in qs[i : i + BATCH]
        ]
        yield i, batch, FIRST + i * DRAWS


def part(key, i):
    return OUT / key / f"answers-{i:04d}.jsonl"


def check(rows, batch, first, graded=True):
    assert [(r["id"], r["slot"], r["seed"]) for r in rows] == [
        (q["id"], i, first + j * DRAWS + i)
        for j, q in enumerate(batch)
        for i in range(DRAWS)
    ]
    if graded:
        for r in rows:
            assert 0 < r["length"] <= 2048 and isinstance(r["stopped"], bool)
            assert (
                len(r["scores"]) == 8
                and set(r["scores"]) <= set("PWRT")
                or r["scores"] == "I" * 8
            )
            assert r["stopped"] or (r["length"] == 2048 and r["scores"] == "I" * 8)


def checked(path, batch, first):
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    check(rows, batch, first)
    return rows


def prepare(selected):
    import os
    from transformers import AutoTokenizer
    from rollout import prompt
    from codeforces_pairs import REVISION

    data = read(selected)
    qs = data.pop("rows")
    assert len(qs) == 251 and len({q["id"] for q in qs}) == len(qs)
    tok = AutoTokenizer.from_pretrained(os.environ["MODEL"])
    longest = max(len(prompt(tok, q)) for q in qs)
    assert longest <= 2048
    for q in qs:
        assert len(q["tests"]) == len({tuple(x.split()) for x, y in q["tests"]}) == 8
        assert len(set(q["indices"])) == 8 and len({y for x, y in q["tests"]}) > 1
    spec = settings()
    OUT.mkdir(exist_ok=False)
    save(OUT / "audit.json", [])
    save(OUT / "test.json", qs)
    plan = dict(
        settings=spec,
        n=len(qs),
        longest_prompt=longest,
        source="open-r1/codeforces",
        revision=REVISION,
        sha={k: digest(OUT / f"{k}.json") for k in ("test", "audit")},
        selection_script=digest(HERE / "select_items.py"),
        **data,
    )
    save(OUT / "plan.json", plan)
    (OUT / "plan.sha256").write_text(digest(OUT / "plan.json") + "\n")
    assert frozen() == qs
    print(len(qs), len(qs) * len(JOBS) * DRAWS, longest)


if __name__ == "__main__":
    import sys

    prepare(Path(sys.argv[1]))
