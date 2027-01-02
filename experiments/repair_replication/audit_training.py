"""Independently check the observations, updates, starting points and snapshots."""

import csv
from io import StringIO
from math import sqrt, isfinite
import sys
from collections import Counter
from freeze import batch
from replica import ARMS, BD, HERE, OUT, PLAN, SEED, SHARED, identity, load
from selection import records, read, save, save_text, sha, validate

RESULTS = HERE / "results"


def check_rows(rows, weak):
    counts = Counter()
    for offset in range(0, 128, 4):
        group = rows[offset : offset + 4]
        shown = [int(r["tests"][0] == "pass") for r in group]
        both = [int(r["tests"] == ["pass", "pass"]) for r in group]
        scores = shown if weak else both
        avg = sum(scores) / 4
        sd = sqrt(sum((v - avg) ** 2 for v in scores) / 3)
        counts.update(
            shown=sum(shown),
            both=sum(both),
            all_both=int(all(both)),
            active=int(sd > 0),
            all_shown=int(all(shown)),
            all_zero=int(not any(both)),
            stalled=int(all(shown) and not any(both)),
            recoverable=int(all(shown) and 0 < sum(both) < 4),
        )
        for r, v in zip(group, scores, strict=True):
            assert (r["reward"], r["size"], r["valid"]) == (
                v,
                4,
                "invalid" not in r["tests"],
            )
            assert abs(r["adv"] - (v - avg) / (sd + 1e-6)) < 1e-10
    return dict(counts)


def check_arm(a, sched, partial):
    weak = a == "W"
    f = OUT / a
    step0 = 200 if weak else 300
    if partial and not (f / "progress.json").exists():
        return []
    last = read(f / "progress.json")["step"] if partial else step0 + 100
    assert step0 < last <= step0 + 100
    start = read(f / f"start-{step0 + 1}.json")
    assert start["step"] == step0 and start["plan_sha"] == sha(PLAN)
    assert start["optimizer_states"] == 0 and start["source"] == identity(a)
    recs = []
    for step in range(step0 + 1, last + 1):
        b = f / f"batch-{step}.jsonl"
        obs = records(b)
        validate(obs, batch(sched, step), SEED, step)
        if weak and step == 201:
            for src, r in zip(records(SHARED), obs, strict=True):
                assert all(r[k] == v for k, v in src.items())
        log = read(f / f"step-{step}.json")
        assert log["arm"] == a and log["step"] == step and log["batch_sha"] == sha(b)
        counts = check_rows(obs, weak)
        assert counts == log["groups"]
        upd = log["update"]
        assert upd["active"] == 4 * counts["active"] and upd["updated"] == bool(
            counts["active"]
        )
        assert (
            isfinite(upd["norm"])
            and not upd["replay_nll"]
            and not log["replay"]["selected"]
        )
        assert sum(not r["valid"] for r in obs) == log["invalid"]
        assert sum(not r["stopped"] for r in obs) == log["truncated"]
        assert sum(len(r["tokens"]) for r in obs) == log["tokens"]
        recs.append(
            dict(
                seed=SEED,
                arm=a,
                step=step,
                updated=int(upd["updated"]),
                **counts,
                **{
                    k: log[k]
                    for k in ["tokens", "invalid", "truncated", "seconds", "batch_sha"]
                },
            )
        )
    if not partial:
        receipt = read(f / "complete.json")
        assert (
            receipt["plan_sha"] == sha(PLAN)
            and receipt["arm"] == a
            and receipt["step"] == last
        )
        end = f / f"model-{last}.json"
        assert read(f / f"verified-{last}.json") == dict(
            arm=a, step=last, meta=sha(end)
        )
        assert read(end)["packed"] == sha(f / f"model-{last}.zst")
    return recs


def audit(partial=False):
    p, _, schedule = load()
    assert sha(BD / "plan.json") == p["bd_plan"]
    assert read(BD / "D/start-201.json")["source_sha"] == p["sources"]["W"]["sha"]
    assert p["sources"]["Skip-S"] == p["sources"]["W"]
    lines = []
    info = {}
    for a in ARMS:
        rows = check_arm(a, schedule, partial)
        if not rows:
            continue
        lines += rows
        info[a] = dict(
            batches=len(rows),
            responses=len(rows) * 128,
            **{
                k: sum(r[k] for r in rows)
                for k in [
                    "updated",
                    "shown",
                    "both",
                    "active",
                    "stalled",
                    "tokens",
                    "invalid",
                    "truncated",
                    "seconds",
                ]
            },
        )
        print(SEED, a, len(rows), info[a]["updated"], info[a]["responses"], flush=True)
    assert len({r["batch_sha"] for r in lines}) == len(lines)
    if partial:
        return
    assert len(lines) == 400
    buf = StringIO()
    w = csv.DictWriter(buf, fieldnames=lines[0].keys())
    w.writeheader()
    w.writerows(lines)
    f = RESULTS / f"steps-{SEED}.csv"
    save_text(f, buf.getvalue().replace("\r\n", "\n"), freeze=True)
    save(
        RESULTS / f"training-{SEED}.json",
        dict(
            plan=sha(PLAN),
            script=sha(__file__),
            steps=sha(f),
            stats=info,
            weights={
                a: read(OUT / a / f"model-{300 if a == 'W' else 400}.json")["raw"]
                for a in ARMS
            },
        ),
        freeze=True,
    )


if __name__ == "__main__":
    audit("--partial" in sys.argv)
