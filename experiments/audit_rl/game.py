"""Precommit test selection and the experiment before any new updates."""

import json
import random
from concurrent.futures import ThreadPoolExecutor
from design import OUT, WORK, load, read, save, digest
from plan import assign

SOURCE = OUT.parent / "partial-02"
BASE = OUT.parent / "weak-repair-01"
START = WORK / SOURCE.name / "A"
ARMS = "HMGAPR"
STEPS = 192
CHECKS = [96, STEPS]
GRID = [(i, j, 12 - i - j) for i in range(13) for j in range(13 - i)]


def schedule():
    data = [{k: q[k] for k in ("id", "prompt", "examples")} for q in load("train")]
    rng = random.Random(420383)
    seq = []
    while len(seq) < STEPS * 12:
        part = rng.sample(data, len(data))
        rem = len(seq) % 12
        if rem and {q["id"] for q in seq[-rem:]}.intersection(
            q["id"] for q in part[: 12 - rem]
        ):
            continue
        seq.extend(part)
    return [seq[s : s + 12] for s in range(0, STEPS * 12, 12)]


def robust(values, first):
    others = [j for j in range(4) if j != first]
    patterns = [
        [i for i, t in enumerate(others) if v[t] == "W"]
        for v in values
        if v[first] == "P"
    ]
    patterns = [p for p in patterns if p]
    if not patterns:
        return [1 / 3] * 3

    def obj(p):
        vals = [sum(p[i] for i in f) for f in patterns]
        return min(vals), sum(vals)

    groups = {}
    for p in GRID:
        groups.setdefault(obj(p), []).append(p)
    opt = groups[max(groups)]
    return [sum(p[j] for p in opt) / (12 * len(opt)) for j in range(3)]


def profiles(values):
    assert len(values) == 48 and all(
        len(v) == 4 and set(v) <= set("PWRTI") for v in values
    )
    return dict(
        hard=[sum(v[j] == "W" for v in values) for j in range(4)],
        game=[robust(values, j) for j in range(4)],
    )


class Allocation:
    def __init__(self, arm):
        assert arm in ARMS
        self.arm = arm
        self.prior = load("prior")
        self.recent = {}

    def observe(self, rows):
        if self.arm != "A":
            return
        # Random first tests only, so targeted audits don't bias the online rates.
        order, _ = draws(rows[0]["round"])
        for i in range(12):
            t = order[i][0]
            group = rows[4 * i : 4 * i + 4]
            q = group[0]["id"]
            a = self.recent.setdefault(q, [[v / 12, 4] for v in self.prior[q]["hard"]])
            assert all(r["scores"][t] != "-" for r in group)
            a[t][0] = 0.8 * a[t][0] + sum(r["scores"][t] == "W" for r in group)
            a[t][1] = 0.8 * a[t][1] + 4

    def decide(self, step, ids):
        order, rank = draws(step)
        coin = random.Random(58000000 + step)
        for i, q in enumerate(ids):
            first, *tail = order[i]
            prof = self.prior[q]
            explore = coin.random() < 0.25
            if self.arm in "PR" or (self.arm in "MA" and explore):
                continue
            score = prof["hard"]
            if self.arm == "G":
                choices = sorted(tail)
                w = prof["game"][first]
                chosen = random.Random(64000000 + step * 12 + i).choices(
                    choices, weights=w, k=1
                )[0]
                tail.remove(chosen)
                order[i] = [first, chosen] + sorted(tail, key=lambda t: -score[t])
            else:
                if self.arm == "A" and q in self.recent:
                    score = [w / n for w, n in self.recent[q]]
                order[i] = [first] + sorted(tail, key=lambda t: -score[t])
        return order, rank


def draws(step):
    rng = random.Random(42038300 + step)
    return [rng.sample(range(4), 4) for _ in range(12)], rng.sample(range(12), 12)


def requests(arm, order, rank, query):
    assert len(order) == 12 and all(sorted(v) == [0, 1, 2, 3] for v in order)
    survivors = [list(range(i * 4, i * 4 + 4)) for i in range(12)]
    trace = [["-"] * 4 for _ in range(48)]
    eligible = list(range(12))
    used = 0
    for d in range(4):
        jobs = []
        checked = []
        for i in sorted(
            eligible, key=lambda g: (arm != "R" and len(survivors[g]) == 4, rank[g])
        ):
            active = survivors[i]
            if not active or used + len(active) > 72:
                continue
            jobs.extend((j, order[i][d]) for j in active)
            used += len(active)
            checked.append(i)
        if not jobs:
            break
        for (j, t), v in zip(jobs, query(jobs), strict=True):
            assert v in "PWRTI" and trace[j][t] == "-"
            trace[j][t] = v
            if v != "P":
                survivors[j // 4].remove(j)
        eligible = checked
    return ["".join(t) for t in trace]


def apply(rows, step, alloc, decision):
    arm = alloc.arm
    got = requests(arm, *decision, lambda jobs: [rows[i]["scores"][j] for i, j in jobs])
    assert got == [r["scores"] for r in rows]
    for r, v in zip(rows, got):
        paid = set(v) <= set("P-")
        r.update(valid="I" not in v, T=paid, W=paid, round=step)
    assign(rows, "T", 42, step)
    alloc.observe(rows)
    ns = [sum(r["reward"] for r in rows[i : i + 4]) for i in range(0, 48, 4)]
    return dict(
        active=sum(0 < n < 4 for n in ns),
        passed=sum(ns),
        calls=sum(4 - v.count("-") for v in got),
        zero=ns.count(0),
        tied=ns.count(4),
    )


def lines(p):
    return [json.loads(line) for line in p.read_text().splitlines()]


def prepare():
    base = read(BASE / "plan.json")
    assert digest(START / "model-383.pt") == base["model_sha"]
    assert all(digest(BASE / f"{k}.json") == v for k, v in base["sha"].items())
    hist = {q["id"]: [] for q in read(BASE / "train.json")}
    with ThreadPoolExecutor(8) as pool:
        for rows in pool.map(
            lines, [SOURCE / "A" / f"batch-{j}.jsonl" for j in range(1, 384)]
        ):
            for r in rows:
                hist[r["id"]].append(r["scores"])
    prior = {k: profiles(v) for k, v in hist.items()}
    OUT.mkdir()
    for part in base["sha"]:
        (OUT / f"{part}.json").write_bytes((BASE / f"{part}.json").read_bytes())
    save(OUT / "prior.json", prior)
    plan = dict(
        base,
        steps=STEPS,
        checkpoints=CHECKS,
        arms=dict(
            H="descending historical W count",
            M="75% H, 25% uniform order",
            G="maximin second test on 1/12 grid, then H",
            A="75% adaptive W rate from random first probes only, 25% uniform",
            P="uniform order, priority for groups with a score difference",
            R="uniform order, random group priority",
        ),
        controls="P,R continue prior step 96. Other arms use same group priority as P. Source A383 historical four training checks only; no last four.",
        evaluation="918 new tasks, 8 draws per model at 96 and 192. Same eval streams and generation caps as weak-repair-01. Training-task effects from post-update audits.",
        primary="M-H at 192 for old-pass audit W (lower) and all eight pass (higher), plus change in these contrasts from 96 to 192. Paired task bootstrap 98.75% intervals across four. Report score reversal only when the 96 and 192 point estimates flip and paired change excludes zero. Other comparisons exploratory.",
        other="All arms vs P, R and frozen source. Invalid, truncation, partial among stopped, length, token budget, weak-suite leak. Report actual compute and test calls. No early stopping or seed selection.",
        sha={**base["sha"], "prior": digest(OUT / "prior.json")},
    )
    plan.pop("eval")
    save(OUT / "plan.json", plan)
    for a in ARMS:
        (OUT / a).mkdir()
        (WORK / OUT.name / a).mkdir(parents=True)
    assert all(len({q["id"] for q in qs}) == 12 for qs in schedule())
    print(OUT)


if __name__ == "__main__":
    prepare()
