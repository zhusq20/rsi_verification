"""Plug a conditional policy into the unchanged audit_rl sampling and training pipeline."""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from audit_rl.game import (
    OUT,
    WORK,
    START,
    SOURCE,
    CHECKS,
    STEPS,
    BASE,
    lines,
    read,
    save,
    load,
    digest,
    draws,
    apply,
    schedule,
    requests,
)

__all__ = [
    "ARMS",
    "Allocation",
    "OUT",
    "WORK",
    "START",
    "SOURCE",
    "CHECKS",
    "STEPS",
    "BASE",
    "lines",
    "read",
    "save",
    "load",
    "digest",
    "draws",
    "apply",
    "schedule",
    "requests",
]
REF = OUT.parent / "audit-game-01"
ARMS = "CH"


def profile(history):
    assert len(history) == 48 and all(
        len(s) == 4 and set(s) <= set("PWRTI") for s in history
    )
    result = []
    for mask in range(16):
        kept = [
            s
            for s in history
            if all(not mask & (1 << j) or v == "P" for j, v in enumerate(s))
        ]
        result.append([len(kept), *[sum(s[j] == "W" for s in kept) for j in range(4)]])
    return result


def selection(arm, prof, draw):
    first, *tail = draw
    picked = [first]
    mask = 1 << first
    while tail:
        # All alternatives share the same denominator. Zero support and ties fall
        # back to the marginal historical rate and then the original random order.
        t = max(
            tail, key=lambda j: (prof[mask if arm == "C" else 0][j + 1], prof[0][j + 1])
        )
        picked.append(t)
        mask |= 1 << t
        tail.remove(t)
    return picked


class Allocation:
    def __init__(self, arm):
        assert arm in ARMS
        self.arm = arm
        self.prior = load("conditional")

    def decide(self, step, ids):
        order, rank = draws(step)
        return [
            selection(self.arm, self.prior[q], draw)
            for q, draw in zip(ids, order, strict=True)
        ], rank

    def observe(self, rows):
        pass


def prepare():
    assert not OUT.exists()
    base = read(REF / "plan.json")
    assert digest(START / "model-383.pt") == base["model_sha"]
    assert all(digest(REF / f"{k}.json") == v for k, v in base["sha"].items())
    assert read(REF / "result.json")["sha"]["plan.json"] == digest(REF / "plan.json")
    hist = {q["id"]: [] for q in read(REF / "train.json")}
    with ThreadPoolExecutor(8) as pool:
        for rows in pool.map(
            lines, [SOURCE / "A" / f"batch-{n}.jsonl" for n in range(1, 384)]
        ):
            for r in rows:
                hist[r["id"]].append(r["scores"])
    prof = {q: profile(v) for q, v in hist.items()}
    prev = read(REF / "prior.json")
    assert len(prof) == 383 and all(prof[q][0][1:] == prev[q]["hard"] for q in prof)
    OUT.mkdir()
    for k in ("train", "audit", "test"):
        (OUT / f"{k}.json").write_bytes((REF / f"{k}.json").read_bytes())
    save(OUT / "conditional.json", prof)
    plan = dict(
        base,
        arms={
            "H": base["arms"]["H"],
            "C": "Choose largest historical Pr(W | all prior tests passed), then H, then original uniform tie order. Zero support uses H.",
        },
        controls="Reuse audit-game-01/H at both checkpoints. C from A383, same FP32 optimizer, batch schedule, first test, group priorities, stream IDs, training budget and cap. Only the order of follow-ups changes.",
        primary="C minus H on 918 held-out tasks at step 192. Two endpoints: old-test-pass with withheld W among stopped draws (ratio of totals, lower), and eight-test success per draw (higher). Joint benefit requires both paired 97.5% Bonferroni percentile intervals strictly favorable. 10000 task bootstrap replicates, RNG 421.",
        other="Report unconditional old-pass/withheld-W, wrong among old passes, all-weak-pass leak, truncation, invalid, pass@8, 2048/4096/8192/16384 output tokens per task, step 96, credit and offline paired replays. Exploratory 95% intervals. No selection. Actual calls and generated tokens reported separately.",
        sha={
            **{k: v for k, v in base["sha"].items() if k != "prior"},
            "conditional": digest(OUT / "conditional.json"),
        },
        reference_plan=digest(REF / "plan.json"),
        reference_result=digest(REF / "result.json"),
        rule_sha=digest(Path(__file__)),
    )
    save(OUT / "plan.json", plan)
    (OUT / "H").symlink_to(REF / "H", target_is_directory=True)
    (OUT / "C").mkdir()
    tmp = Path("/dev/shm") / f"rsi-{OUT.name}"
    tmp.mkdir(mode=0o700)
    (tmp / "C").mkdir()
    (WORK / OUT.name).symlink_to(tmp, target_is_directory=True)
    a, b = Allocation("C"), Allocation("H")
    diffs = [0] * 4
    for i, batch in enumerate(schedule(), 1):
        ids = [q["id"] for q in batch]
        c, rank = a.decide(i, ids)
        h, r = b.decide(i, ids)
        assert rank == r and [h, r] == read(REF / "H" / f"step-{i}.json")["decision"]
        for x, y in zip(c, h):
            assert x[0] == y[0] and sorted(x) == list(range(4))
            for j in range(4):
                diffs[j] += x[j] != y[j]
    print("Differences by position on all 2304 scheduled groups", diffs)
    assert 0 < diffs[1] < 2304


if __name__ == "__main__":
    prepare()
