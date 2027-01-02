"""One frozen continuation protocol, with separate train, audit and development files."""

import hashlib
import json
import os
import random
import re
import shutil
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
P2 = ROOT / "runs/full_rl/feedback-01"
RUN = ROOT / "runs/full_rl/hidden-confirm-01"
CACHE = Path("/dev/shm/rsi_partial") / RUN.name
PLAN = RUN / "plan.json"
SEEDS = (42, 137)
ARMS = ("confirm4", "rotate", "matched", "sequential4")
FIRST, LAST = 401, 800
BATCH, DRAWS, EVAL_DRAWS = 32, 4, 16
CPU = "/opt/conda/bin/python"


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(8 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def read(path):
    return json.loads(path.read_text())


def write(path, data, *, frozen=False):
    text = json.dumps(data, ensure_ascii=False, allow_nan=False, indent=1) + "\n"
    if frozen and path.exists():
        assert path.read_text() == text, path
        return
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    tmp.write_text(text)
    tmp.replace(path)


def source(seed):
    return P2 / str(seed) / "p2/trunk/model.pt"


def initial(seed):
    return CACHE / f"trunk-{seed}.pt"


def file(name):
    path = RUN / name
    assert sha(path) == read(PLAN)["frozen"][name]
    return read(path)


def protocol():
    return dict(
        model="Qwen3-1.7B",
        seeds=list(SEEDS),
        arms=list(ARMS),
        first=FIRST,
        last=LAST,
        train_questions=512,
        batch=BATCH,
        draws=DRAWS,
        max_checks=BATCH * DRAWS,
        train_tests=list(range(1, 9)),
        audit=[9, 10],
        depth=4,
        screen=3,
        temperature=0.75,
        max_new_tokens=2048,
        lr=1e-6,
        reset_optimizer=True,
        objective="AdamW, no weight decay, clip 1, fixed denominator 128, no replay",
        pairs="one +1/-1 per selected group; matched carries any deficit forward within seed",
        rotate="all four, sample std + 1e-6",
        reward="binary, invalid counts as failed query; no execution feedback in prompts",
        primary="confirm4 minus rotate in 10/10 dev pass@1, average over questions and seeds",
        dev_questions=93,
        dev_draws=EVAL_DRAWS,
        dev_seed_offset=500000,
        bootstrap="resample paired questions 5000 times, share indices across both seeds, percentile 95%, RNG 20261230",
        wrong="positive with >=1 wrong output on tests 9-10, denominators all and positive",
        decision="dev only: both seeds improve vs rotate, error reinforcement falls, check truncation and matched before fresh confirmation",
    )


def scripts():
    names = [
        "hidden_confirm/" + f + ".py" for f in ("study", "decide", "verifier", "online")
    ]
    names += [
        "signal_replay/objective.py",
        "feedback_rl/sample.py",
        "hidden_rl/slime_hidden.py",
        "hidden_rl/seeded_sampling.py",
        "hidden_rl/paid_worker.py",
        "transfer/batch_judge.py",
        "full_rl/rollout.py",
        "full_rl/isolated.py",
        "full_rl/sandbox.py",
    ]
    paths = [HERE.parent / f for f in names] + [
        ROOT / "research_notes/hidden_pairs/policy.py"
    ]
    return {str(p.relative_to(ROOT)): sha(p) for p in paths}


def verify():
    plan = read(PLAN)
    assert plan["protocol"] == protocol() and plan["code"] == scripts()
    return plan


def prepare():
    assert __debug__ and Path(os.environ["CONFIRM_RUN"]) == RUN
    p2 = read(P2 / "plan.json")
    old = Path(p2["source"])
    assert Path(os.environ["OUT"]) == old
    RUN.mkdir(exist_ok=True)
    CACHE.mkdir(exist_ok=True, parents=True)
    frozen = {}

    def freeze(name, data):
        path = RUN / name
        write(path, data, frozen=True)
        frozen[name] = sha(path)

    for name, digest in p2["weights"].items():
        assert sha(Path(os.environ["MODEL"]) / name) == digest
    for name, digest in p2["data"].items():
        assert sha(old / name) == digest
    ids = {}
    for split, n in (("train", 512), ("eval", 93)):
        rows = [
            json.loads(x) for x in (old / f"{split}.jsonl").read_text().splitlines()
        ]
        assert all(
            set(q) == {"id", "prompt"}
            and not re.search(r"\b(?:examples?|samples?)\b", q["prompt"], re.I)
            for q in rows
        )
        qs = {q["id"]: dict(q, examples=[]) for q in rows}
        ts = [
            json.loads(x)
            for x in (old / f"{split}-tests.jsonl").read_text().splitlines()
        ]
        tests = {q["id"]: q["tests"] for q in ts}
        assert len(rows) == len(qs) == len(ts) == n and qs.keys() == tests.keys()
        assert all(
            len(t) == len({" ".join(x.split()) for x, y in t}) == 10
            for t in tests.values()
        )
        freeze(split + "-prompts.json", qs)
        if split == "train":
            freeze("paid.json", {k: v[:8] for k, v in tests.items()})
            freeze("audit.json", {k: v[8:] for k, v in tests.items()})
        else:
            freeze("dev.json", tests)
        ids[split] = list(qs)
    assert set(ids["train"]).isdisjoint(ids["eval"])
    trunks = {}
    for seed in SEEDS:
        prefix = P2 / str(seed)
        record = read(prefix / "p2/trunk/complete.json")
        assert (
            record["step"] == 400
            and record["seed"] == seed
            and record["replicas_match"]
        )
        schedule = read(prefix / "order.json")
        expected = []
        for i in range(50):
            order = ids["train"].copy()
            random.Random(seed + i).shuffle(order)
            expected.extend(order)
        assert expected == schedule
        freeze(f"order-{seed}.json", schedule)
        if not initial(seed).exists():
            tmp = initial(seed).with_suffix(".tmp")
            shutil.copyfile(source(seed), tmp)
            tmp.replace(initial(seed))
        digest = sha(initial(seed))
        assert digest == sha(source(seed))
        trunks[seed] = digest
        print("verified", seed, digest, flush=True)
    assert len(set(trunks.values())) == 2
    write(
        PLAN,
        dict(
            protocol=protocol(),
            trunks=trunks,
            source=str(P2),
            data=p2["data"],
            weights=p2["weights"],
            frozen=frozen,
            code=scripts(),
        ),
        frozen=True,
    )
    verify()
    print(PLAN, sha(PLAN))


if __name__ == "__main__":
    prepare()
