from design import OUT, WORK, read, save, digest, load
import random
from plan import assign

ARMS = "RPTU"
STEPS = 96
SOURCE = OUT.parent / "partial-02"
START = WORK / SOURCE.name / "A"
N = 8
CHECKS = [STEPS]


def schedule():
    data = load("train")
    data = [{k: q[k] for k in ("id", "prompt", "examples")} for q in data]
    rng = random.Random(420383)
    seq = []
    while len(seq) < STEPS * 12:
        part = rng.sample(data, len(data))
        if len({q["id"] for q in seq + part}) != 383:
            raise ValueError
        rem = len(seq) % 12
        if rem and {q["id"] for q in seq[-rem:]}.intersection(
            q["id"] for q in part[: 12 - rem]
        ):
            continue
        seq.extend(part)
    return [seq[s : s + 12] for s in range(0, STEPS * 12, 12)]


def requests(arm, step, query):
    """Ask one round at a time. Only previously accepted programs are rechecked."""
    assert arm in ARMS
    rng = random.Random(42038300 + step)
    order = [rng.sample(range(4), 4) for _ in range(12)]
    rank = rng.sample(range(12), 12)
    survivors = [list(range(i * 4, i * 4 + 4)) for i in range(12)]
    traces = [["-"] * 4 for _ in range(48)]
    used = 0
    eligible = list(range(12))
    for d in range(4):
        if arm == "U" and d == 2:
            break

        def priority(g):
            tied = len(survivors[g]) == 4
            return (tied if arm == "P" else not tied if arm == "T" else False, rank[g])

        jobs = []
        checked = []
        for g in sorted(eligible, key=priority):
            idx = list(range(g * 4, g * 4 + 4)) if arm == "U" else survivors[g]
            if not idx or used + len(idx) > 72:
                continue
            jobs.extend((i, order[g][d]) for i in idx)
            used += len(idx)
            checked.append(g)
        if not jobs:
            break
        for (i, t), s in zip(jobs, query(jobs), strict=True):
            assert s in "PWRTI" and traces[i][t] == "-"
            traces[i][t] = s
            if s != "P" and i in survivors[i // 4]:
                survivors[i // 4].remove(i)
        eligible = checked
    return ["".join(x) for x in traces]


def rewards(rows, arm, step):
    assert len(rows) == 48
    trace = requests(arm, step, lambda jobs: [rows[i]["scores"][t] for i, t in jobs])
    assert trace == [r["scores"] for r in rows]
    for r, s in zip(rows, trace):
        paid = all(c in "P-" for c in s)
        r.update(valid="I" not in s, T=paid, W=paid)
    assign(rows, "T", 42, step)
    paid = [sum(r["reward"] for r in rows[i : i + 4]) for i in range(0, 48, 4)]
    return dict(
        active=sum(0 < n < 4 for n in paid),
        passed=sum(paid),
        calls=sum(4 - s.count("-") for s in trace),
        zero=paid.count(0),
        tied=paid.count(4),
    )


def prepare():
    old = read(SOURCE / "plan.json")
    meta = read(SOURCE / "A/model-383.json")
    assert digest(START / "model-383.pt") == meta["sha"]
    train = read(SOURCE / "train.json")
    seen = read(SOURCE / "audit.json")
    extra = read(OUT.parent / "boundary-cf-v1/400/expanded/items.json")
    new = [
        dict(id=q["id"], prompt=q["prompt"], examples=[], tests=q["tests"])
        for q in extra
    ]
    assert len(train) == len(seen) == 383 and len(new) == 918
    assert all(q == dict(v, tests=v["tests"][:4]) for q, v in zip(train, seen))
    assert (
        len({q["id"] for q in seen + new})
        == len({"".join(q["prompt"].split()) for q in seen + new})
        == 1301
    )
    assert all(
        len(q["tests"]) == len({tuple(t.split()) for t, y in q["tests"]}) == 8
        for q in seen + new
    )
    assert all(
        digest(SOURCE / f"{k}.json") == old["sha"][k] for k in ["train", "audit"]
    )
    OUT.mkdir(exist_ok=False)
    for k, v in dict(train=train, audit=seen, test=new).items():
        save(OUT / f"{k}.json", v)
    save(
        OUT / "plan.json",
        dict(
            source="partial-02/A/383",
            model_sha=meta["sha"],
            optimizer="continue identical FP32 AdamW state at A383",
            steps=STEPS,
            seed=42,
            lr=1e-6,
            draws=4,
            batch=12,
            calls_cap=72,
            temperature=0.75,
            max_tokens=2048,
            checkpoints=CHECKS,
            arms=dict(
                R="random recycle",
                P="active first",
                T="ties first",
                U="uniform second test for six groups",
            ),
            eval_draws=N,
            eval_seed=96000000,
            eval="8 separate draws per question, frozen source and final arms, 918 held out and 383 seen separately. No checkpoint selection.",
            primary="P-R on 918: old single pass AND wrong output in last four per draw down, eight-pass per draw up. Also require improvement vs frozen start for repair. Report all 4 paired task bootstrap contrasts at 98.75% and 95%; single training seed. Extra analyses descriptive.",
            other="audit-only pass, invalid/truncated, old test pass, pooled per-question pass@8; other arms vs R and start",
            sha={k: digest(OUT / f"{k}.json") for k in ("train", "audit", "test")},
        ),
    )
    assert all(len({q["id"] for q in batch}) == 12 for batch in schedule())
    for a in "SRPTU":
        (OUT / a).mkdir()
        (WORK / OUT.name / a).mkdir(parents=True)
    print(OUT, read(OUT / "plan.json"))


if __name__ == "__main__":
    prepare()
