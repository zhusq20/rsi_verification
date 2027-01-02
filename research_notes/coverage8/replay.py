"""Replay identical trajectories. Never use the held-out audit or future state to choose tests."""

from collections import Counter, defaultdict
from pathlib import Path
import argparse

from study import RUN, PLAN, read, sha, file
from experiments.hidden_confirm.decide import permutations
from research_notes.verified_group.policy import centered
from .policy import select

HERE = Path(__file__).resolve().parent
CACHE = RUN.with_name("coverage8-offline-01")
VARIANTS = (
    "group8",
    "priority",
    "uniform",
    "all_slots",
    "second_test",
    "coverage8",
    "extra4",
    "all8",
)


def batches(seed, steps, arm="group8"):
    root = CACHE / str(seed) / arm
    order = file(f"order-{seed}.json")
    meta = read(root / "plan.json")
    assert meta["parent"] == sha(PLAN) and meta["script"] == sha(HERE / "complete.py")
    out = []
    for start in range(1, steps + 1, 16):
        for b in read(root / f"block-{start:03}.json"):
            i = b["step"]
            assert (
                len(out) + 1 == i
                and b["ids"] == order[(i - 1) * 32 : i * 32]
                and len(b["rows"]) == 128
            )
            assert all(bool(r[1]) == (r[0] == "1" * 8) for r in b["rows"])
            out.append((b, *permutations(seed, i)))
    assert len(out) == steps
    return out


def compare(seed, data, name, *, original=True):
    past = {}
    freq = defaultdict(Counter)
    c = Counter()
    for b, order, tests, priority in data:
        ids = b["ids"]
        rows = b["rows"]

        def ask(g, a, j):
            pos = tests[g].index(j)
            return rows[4 * g + a][0][pos] == "1"

        if name == "all8":
            ws = [
                centered([r[0] == "1" * 8 for r in rows[i : i + 4]])
                for i in range(0, 128, 4)
            ]
            calls = sum(len(r[0]) for r in rows)
        else:
            ws, trace, change = select(
                ids, order, tests, priority, ask, past, method=name
            )
            past.update(change)
            calls = len(trace)
            assert calls <= 128
            paid = defaultdict(dict)
            for g, a, j, ok in trace:
                assert j not in paid[g, a] and 0 <= j < 8
                paid[g, a][j] = ok
            for g, weights in enumerate(ws):
                for a, w in enumerate(weights):
                    if w > 0:
                        assert len(paid[g, a]) == 8 and all(paid[g, a].values())
                    if w < 0:
                        assert False in paid[g, a].values()
            if name == "group8" and original:
                assert calls == b["calls"] and [v for w in ws for v in w] == [
                    r[2] for r in rows
                ]
                counts = Counter(4 * g + a for g, a, j, ok in trace)
                assert [counts[i] for i in range(128)] == [r[3] for r in rows]
        c["calls"] += calls
        c["updates"] += int(any(any(w) for w in ws))
        for g, (q, weights) in enumerate(zip(ids, ws, strict=True)):
            if not any(weights):
                continue
            assert abs(sum(weights)) < 1e-8
            c["groups"] += 1
            cnt = freq[q]
            cnt["hits"] += 1
            for a, w in enumerate(weights):
                if not w:
                    continue
                seq, m, _, _, length, stop, _, _ = rows[g * 4 + a]
                c["tokens"] += length
                c["neg_cut"] += 1 - stop
                if w < 0:
                    assert not m
                    continue
                assert m and seq == "1" * 8
                cnt["pos"] += 1
                cnt["good"] += int(m == "11")
                cnt["wrong"] += int("0" in m)
                c["wrong_mass"] += w * int("0" in m)
                c["mass"] += w
                if m == "11" and "first" not in cnt:
                    cnt["first"] = b["step"]
    positive = sum(v["pos"] for v in freq.values())
    good = sum(v["good"] for v in freq.values())
    wrong = sum(v["wrong"] for v in freq.values())
    strict = {q for q, v in freq.items() if v["good"]}
    result = dict(
        seed=seed,
        method=name,
        steps=len(data),
        coverage=len(freq),
        strict=len(strict),
        early=sum(v.get("first", 801) <= 160 for v in freq.values()),
        twice=sum(v["good"] >= 2 for v in freq.values()),
        positive=positive,
        good=good,
        wrong=wrong,
        wrong_pct=round(100 * wrong / positive, 4),
        wrong_all_pct=round(100 * wrong / (len(data) * 128), 5),
        q_eff=round(positive**2 / sum(v["pos"] ** 2 for v in freq.values()), 3),
        positive_mass=round(c["mass"], 3),
        mass_wrong_pct=round(100 * c["wrong_mass"] / c["mass"], 4),
        groups=c["groups"],
        updates=c["updates"],
        calls=c["calls"],
        neg_cut=c["neg_cut"],
        tokens=c["tokens"],
    )
    return result, strict, freq


def run(seed, steps, variants):
    data = batches(seed, steps)
    out = []
    sets = {}
    qs = {}
    for name in variants:
        row, strict, freq = compare(seed, data, name)
        sets[name] = strict
        qs[name] = freq
        row.update(new=len(strict - sets["group8"]), lost=len(sets["group8"] - strict))
        out.append(row)
        print(
            seed,
            name,
            *(
                row[k]
                for k in (
                    "coverage",
                    "strict",
                    "early",
                    "twice",
                    "positive",
                    "good",
                    "wrong",
                    "wrong_pct",
                    "groups",
                    "tokens",
                    "new",
                    "lost",
                )
            ),
            flush=True,
        )
    base = out[0]
    if steps == 800:
        ref = read(RUN / str(seed) / "group8" / "result.json")["train"]
        for m, k in [
            ("coverage", "covered"),
            ("positive", "positive"),
            ("wrong", "wrong"),
            ("groups", "groups"),
            ("tokens", "active_tokens"),
            ("calls", "calls"),
            ("updates", "updates"),
        ]:
            assert base[m] == ref[k]
        assert base["good"] == ref["positive"] - ref["audit_failed"]
    return out, qs


if __name__ == "__main__":
    par = argparse.ArgumentParser()
    par.add_argument("--steps", type=int, default=800)
    par.add_argument("--seed", type=int, default=42)
    args = par.parse_args()
    run(args.seed, args.steps, VARIANTS)
