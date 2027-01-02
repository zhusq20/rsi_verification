"""Read-only checks on the training record, paired endpoint analysis."""

import json
import csv
import numpy as np
from collections import Counter
from protocol import OUT, ARMS, STEPS, read, save, schedule, rewards, digest, N
from eval_repair import tasks, check


def lines(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def write(name, rows):
    dest = OUT / name
    tmp = dest.with_suffix(".tmp")
    with tmp.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    tmp.replace(dest)


def audit(count=STEPS):
    first = None
    table = []
    batches = schedule()
    for arm in ARMS:
        root = OUT / arm
        totals = Counter()
        for step, qs in enumerate(batches[:count], 1):
            rows = lines(root / f"batch-{step}.jsonl")
            assert [(r["id"], r["slot"], r["seed"]) for r in rows] == [
                (q["id"], j, 91000000 + step * 128 + 4 * i + j)
                for i, q in enumerate(qs)
                for j in range(4)
            ]
            original = [(r["reward"], r["adv"]) for r in rows]
            c = rewards(rows, arm, step)
            assert original == [(r["reward"], r["adv"]) for r in rows]
            data = read(root / f"step-{step}.json")
            assert c == data["groups"] and 48 <= c["calls"] <= 72
            assert c["active"] * 4 == data["update"]["active"]
            assert data["update"]["updated"] == bool(c["active"])
            totals.update(c)
            totals.update(
                updates=int(data["update"]["updated"]),
                tokens=sum(len(r["tokens"]) for r in rows),
                seconds=data["seconds"],
            )
            if step == 1:
                if first is None:
                    first = rows
                totals["first_matching_R"] = sum(
                    x["tokens"] == y["tokens"] for x, y in zip(rows, first)
                )
        table.append(dict(arm=arm, steps=count, programs=count * 48, **totals))
    write(f"training-{count}.csv", table)
    return table


def measure(rows):
    marks = [r["scores"] for r in rows]

    def avg(pred):
        return sum(pred(x) for x in marks) / N

    return dict(
        partial=avg(lambda s: s[1] == "P" and "W" in s[4:]),
        full=avg(lambda s: s == "PPPPPPPP"),
        audit=avg(lambda s: s[4:] == "PPPP"),
        single=avg(lambda s: s[1] == "P"),
        invalid=avg(lambda s: "I" in s),
        truncated=sum(not r["stopped"] for r in rows) / N,
        pass8=int("PPPPPPPP" in marks),
        runtime=avg(lambda s: "R" in s),
        timeout=avg(lambda s: "T" in s),
        all_weak_wrong=avg(lambda s: s[:4] == "PPPP" and "W" in s[4:]),
        mean_length=sum(r["length"] for r in rows) / N,
    )


def collect(arm):
    out = []
    for n, qs, seed in tasks():
        rows = lines(OUT / arm / f"eval-{n:04d}.jsonl")
        check(rows, qs, seed)
        for j, q in enumerate(qs):
            out.append(
                dict(
                    id=q["id"],
                    split="new" if n + j < 918 else "seen",
                    arm=arm,
                    **measure(rows[N * j : N * (j + 1)]),
                )
            )
    assert len(out) == len({r["id"] for r in out}) == 1301
    return out


def main():
    audit()
    arms = "S" + ARMS
    qrows = {a: collect(a) for a in arms}
    assert all(
        [q["id"] for q in v] == [q["id"] for q in qrows["S"]] for v in qrows.values()
    )
    write("questions.csv", [r for v in qrows.values() for r in v])
    means = []
    contrasts = []
    keys = list(qrows["S"][0])[3:]
    for split in ("new", "seen"):
        x = {
            a: np.array([[r[k] for k in keys] for r in arr if r["split"] == split])
            for a, arr in qrows.items()
        }
        n = len(x["S"])
        weights = (
            np.random.default_rng(421).multinomial(n, np.full(n, 1 / n), 10000) / n
        )
        for a in arms:
            means.append(
                dict(split=split, n=n, arm=a, **dict(zip(keys, x[a].mean(axis=0))))
            )
        for a, b in ("PR", "PS", "RS", "TS", "US", "TR", "UR", "PU", "PT"):
            diff = x[a] - x[b]
            diff[:, :-1] *= 100
            qs = np.percentile(weights @ diff, [0.625, 2.5, 97.5, 99.375], axis=0)
            for k, v, (lo4, lo, hi, hi4) in zip(keys, diff.mean(axis=0), qs.T):
                contrasts.append(
                    dict(
                        split=split,
                        contrast=a + "-" + b,
                        metric=k,
                        estimate=v,
                        lo=lo,
                        hi=hi,
                        lo4=lo4,
                        hi4=hi4,
                    )
                )
    write("means.csv", means)
    write("contrasts.csv", contrasts)
    primary = [
        r
        for r in contrasts
        if r["split"] == "new"
        and r["contrast"] in ("P-R", "P-S")
        and r["metric"] in ("full", "partial")
    ]
    assert len(primary) == 4
    save(
        OUT / "result.json",
        dict(
            primary=primary,
            joint=all(
                r["hi4"] < 0 if r["metric"] == "partial" else r["lo4"] > 0
                for r in primary
            ),
            sha={
                name: digest(OUT / name)
                for name in [
                    "plan.json",
                    "training-96.csv",
                    "questions.csv",
                    "means.csv",
                    "contrasts.csv",
                ]
            },
        ),
    )
    print(primary)


if __name__ == "__main__":
    main()
