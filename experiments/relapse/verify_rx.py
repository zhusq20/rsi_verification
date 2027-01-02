"""Verify start states, sampling streams, rewards, checkpoint receipts, and matched evaluation identities."""

import sys, csv
from collections import Counter
from design_rx import OUT, BASE, HERE, PLAN, CHECKS, ARMS, load, source, identity
from io_rx import EV, EPLAN, inputs
from selection import read, save, records, sha, validate
from factorial import assign

RESULTS = HERE / "results"


def table(file, rows):
    RESULTS.mkdir(exist_ok=True)
    with (RESULTS / file).open("w") as f:
        out = csv.DictWriter(f, list(rows[0]))
        out.writeheader()
        out.writerows(rows)


def train(limit=500):
    plan, pool, schedule = load()
    assert plan["schedule_sha256"] == sha(OUT / "schedule.jsonl")
    assert len(schedule) == 3200 and set(
        Counter((x["id"], x["show"]) for x in schedule).values()
    ) == {4}
    steps = []
    stats = {}
    for m in ARMS:
        root = OUT / m
        meta = read(root / "start-401.json")
        assert (
            meta["plan_sha"] == sha(PLAN)
            and meta["step"] == 400
            and meta["arm"] == m
            and meta["optimizer_states"] == 0
        )
        assert meta["source"] == plan["sources"][m] == identity(m)
        subset = []
        for t in range(401, limit + 1):
            offset = (t - 401) * 32
            z = read(root / f"step-{t}.json")
            f = root / f"batch-{t}.jsonl"
            assert z["arm"] == m and z["step"] == t and z["batch_sha"] == sha(f)
            a = records(f)
            validate(a, schedule[offset : offset + 32], 42, t)
            v = [dict(x) for x in a]
            counts = assign(v, "W")
            assert v == a and counts == z["groups"]
            assert not z["replay"]["selected"] and not z["update"]["replay_nll"]
            assert z["update"]["active"] == 4 * counts["active"]
            assert bool(counts["active"]) == z["update"]["updated"]
            assert sum(len(r["tokens"]) for r in a) == z["tokens"]
            assert sum(not r["stopped"] for r in a) == z["truncated"]
            for r in a:
                assert r["reward"] == int(r["tests"][0] == "pass")
            subset.append(
                dict(
                    arm=m,
                    t=t - 400,
                    updated=int(z["update"]["updated"]),
                    **counts,
                    invalid=z["invalid"],
                    truncated=z["truncated"],
                    tokens=z["tokens"],
                    batch_sha=sha(f),
                )
            )
        steps += subset
        s = dict(
            batches=len(subset),
            samples=128 * len(subset),
            updates=sum(r["updated"] for r in subset),
            skipped=[r["t"] for r in subset if not r["updated"]],
            shown=sum(x["shown"] for x in subset),
            both=sum(x["both"] for x in subset),
        )
        print(m, s, flush=True)
        if limit == 500:
            completion = read(root / "complete.json")
            assert completion["plan_sha"] == sha(PLAN) and completion["step"] == 500
            s["weights"] = {}
            for t in CHECKS:
                sig = identity(m + "@" + str(t - 400))
                assert read(root / f"model-{t}.json")["packed"] == sha(
                    root / f"model-{t}.zst"
                )
                s["weights"][t - 400] = sig
        stats[m] = s
    assert len({x["batch_sha"] for x in steps}) == len(steps)
    if limit == 500:
        table("training.csv", steps)
        save(
            RESULTS / "training.json",
            dict(train_plan=plan, arms=stats, steps=sha(RESULTS / "training.csv")),
            freeze=True,
        )


def panels():
    p = read(EPLAN)
    assert p["script"] == sha(HERE / "panels_rx.py")
    for k, h in p["files"].items():
        assert sha(OUT / k) == h
    raw = {q["id"]: q for q in records(BASE / "pool.jsonl")}
    a, b = [records(OUT / f"{k}-roster.jsonl") for k in ("p0", "p1")]
    assert len({q["cf_id"] for q in a + b}) == len(a + b)
    by = {q["id"]: q for q in inputs("p0_WS", True)}
    for r in a:
        i = r["anchor"]
        h = raw[r["id"]]["hidden"]
        for j in (0, 1):
            q = by[r["id"] + "-" + str(j)]
            assert (
                q["examples"][i] == h[r["abc"][0]]
                and q["examples"][1 - i] == h[r["abc"][1 + j]]
            )
            assert q["hidden"][0] == h[r["abc"][2 - j]]
            assert q["hidden"][1:] == [v for k, v in enumerate(h) if k not in r["abc"]]
            assert (
                len({" ".join(y.split()) for x, y in q["examples"] + [q["hidden"][0]]})
                == 3
            )
            assert (
                len({" ".join(x.split()) for x, y in q["examples"] + q["hidden"]}) == 10
            )
    previous = {q["id"]: q for q in records(BASE / "questions.jsonl")}
    for job in ("p0_WS", "p1_WS@5"):
        for prompt, q in zip(inputs(job), inputs(job, True), strict=True):
            assert prompt == dict(id=q["id"], prompt=q["prompt"], examples=[])
            if job.startswith("p1"):
                assert previous[q["id"]] == q
    print("panels verified", len(a), len(b), flush=True)


if __name__ == "__main__":
    panels()
    train(*map(int, sys.argv[1:]))
