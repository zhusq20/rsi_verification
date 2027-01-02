"""Post-hoc analysis of frozen P2 training-question draws. No optimizer steps."""

import csv
import json
from pathlib import Path
import random

from policy import select, confirm, sequential

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1] / "runs/full_rl/feedback-01"
TRIALS = 64
MODES = ("fixed", "rotate", "two", "random", "ties", "pass_first", "full")


def load(seed, arm):
    base = ROOT / str(seed)
    assignment = json.loads((base / "assignment.json").read_text())
    records = {}
    folder = base / "p2" / arm / "evaluation"
    ref = json.loads((folder / "by_question.json").read_text())
    for f in folder.glob("train-*.jsonl"):
        for line in f.read_text().splitlines():
            r = json.loads(line)
            q = r["id"]
            assert ref[q]["split"] == "train" and len(r["mask"]) == 10
            assert r["slot"] == len(records.setdefault(q, []))
            records[q].append(r["mask"])
    assert len(records) == 512
    groups = []
    for q, answers in sorted(records.items()):
        assert len(answers) == 16
        assert sum(m == "1" * 10 for m in answers) == 16 * ref[q]["strict"]
        s = assignment["paid"][q]
        if arm == "switch" and q in assignment["switch"]:
            s = 1 - s
        groups.extend((q, answers[i : i + 4], s) for i in range(0, 16, 4))
    return groups


def one_test(query, order, tests):
    out = []
    for g, indices in enumerate(order):
        pos, neg = [], []
        for i in indices:
            (pos if query(g, i, tests[g][0]) else neg).append(i)
        out.append((pos[0], neg[0]) if pos and neg else None)
    return out, 4 * len(order)


def run(seed, arm, width):
    groups = load(seed, arm)
    rng = random.Random(42200 + seed)
    # Four groups per question, one per pass through the 512 questions.
    totals = {m: [0] * 6 for m in MODES}
    for depth in (2, 4, 8):
        if depth <= width:
            totals["confirm" + str(depth)] = [0] * 6
            totals["sequential" + str(depth)] = [0] * 6
    extra_rng = random.Random(2100 + seed)
    for trial in range(TRIALS):
        for offset in range(4):
            epoch = groups[offset::4]
            rng.shuffle(epoch)
            for i in range(0, len(epoch), 32):
                batch = epoch[i : i + 32]
                order = [rng.sample(range(4), 4) for _ in batch]
                tests = [rng.sample(range(width), 2) for _ in batch]
                priority = rng.sample(range(32), 32)
                extended = [
                    t + extra_rng.sample(sorted(set(range(width)) - set(t)), width - 2)
                    for t in tests
                ]

                def query(g, a, j):
                    assert j < width <= 8
                    return batch[g][1][a][j] == "1"

                for mode, counts in totals.items():
                    if mode == "fixed":
                        pairs, calls = one_test(
                            query, order, [(s,) for _, _, s in batch]
                        )
                    elif mode == "rotate":
                        pairs, calls = one_test(query, order, tests)
                    elif mode.startswith(("confirm", "sequential")):
                        policy = confirm if mode.startswith("confirm") else sequential
                        pairs, calls = policy(
                            query, order, extended, priority, int(mode[-1])
                        )
                    else:
                        pairs, calls = select(query, order, tests, priority, mode)
                    assert calls <= 128 or mode == "full"
                    counts[0] += calls
                    for g, p in enumerate(pairs):
                        if p is None:
                            continue
                        win, lose = (batch[g][1][j] for j in p)
                        assert lose != "1" * 10
                        if mode not in ("fixed", "rotate"):
                            required = (
                                extended[g][: int(mode[-1])]
                                if mode.startswith(("confirm", "sequential"))
                                else tests[g]
                            )
                            assert all(win[t] == "1" for t in required)
                            assert any(lose[t] != "1" for t in required)
                        counts[1] += 1
                        counts[2] += win == "1" * 10
                        counts[3] += win[8:] != "11"
                        counts[4] += "0" in win[8:]
                        counts[5] += "0" in win
    for mode, (cost, yields, clean, fail, wrong, anywrong) in totals.items():
        yield dict(
            seed=seed,
            model=arm,
            pool=width,
            method=mode,
            groups=len(groups),
            calls=cost / TRIALS,
            pairs=yields / TRIALS,
            all10=clean / TRIALS,
            fail10=(yields - clean) / TRIALS,
            audit_fail=fail / TRIALS,
            audit_wrong=wrong / TRIALS,
            any_wrong=anywrong / TRIALS,
            pct_fail10=100 * (1 - clean / yields),
            pct_audit_fail=100 * fail / yields,
        )


if __name__ == "__main__":
    data = []
    for seed in (42, 137):
        for arm in ("stay", "switch"):
            for width in (2, 8):
                data.extend(run(seed, arm, width))
                print(seed, arm, width, flush=True)
    with (HERE / "summary.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(data[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(data)
