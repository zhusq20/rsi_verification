"""Pair raw WW and archived WS training records with external logs and reward checks."""

import csv
import sys
from io import StringIO
from math import isfinite, sqrt
from concurrent.futures import ThreadPoolExecutor

from collections import Counter
from freeze import OUT, SEED, batch
from replica import HERE, PLAN, PREV, identity, load
from selection import read, records, save, save_text, sha, validate

RESULTS = HERE / "results"


# Same independent calculation as repair_replication/audit_training.py.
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


def verify(partial):
    plan, _, schedule = load()
    root = OUT / "WW"
    start = read(root / "start-301.json")
    assert (
        start["plan_sha"] == sha(PLAN)
        and start["step"] == 300
        and start["optimizer_states"] == 0
    )
    assert start["source"] == plan["sources"]["WW"] == identity("WW")
    old_dir = HERE.parent / "repair_replication/results"
    table = old_dir / f"steps-{SEED}.csv"
    archive = read(old_dir / f"training-{SEED}.json")
    assert (
        sha(table) == archive["steps"]
        and archive["weights"]["W"] == start["source"]["raw"]
    )
    with table.open() as f:
        reference = {int(r["step"]): r for r in csv.DictReader(f) if r["arm"] == "WS"}
    assert sorted(reference) == list(range(301, 401))

    def audit(step):
        info = read(root / f"step-{step}.json")
        assert info["step"] == step and info["arm"] == "WW"
        path = root / f"batch-{step}.jsonl"
        prev = PREV / "WS" / path.name
        assert (
            sha(path) == info["batch_sha"] and sha(prev) == reference[step]["batch_sha"]
        )
        a, b = records(path), records(prev)
        for rows in (a, b):
            validate(rows, batch(schedule, step), SEED, step)
        counts = check_rows(a, True)
        check_rows(b, False)
        if step == 301:

            def observation(r):
                return {k: v for k, v in r.items() if k not in ("reward", "adv")}

            assert list(map(observation, a)) == list(map(observation, b))
        assert counts == info["groups"]
        upd = info["update"]
        assert upd["active"] == 4 * counts["active"] and upd["updated"] == bool(
            counts["active"]
        )
        assert (
            not upd["replay_nll"]
            and not info["replay"]["selected"]
            and isfinite(upd["norm"])
        )
        assert sum(len(r["tokens"]) for r in a) == info["tokens"]
        assert sum(not r["valid"] for r in a) == info["invalid"]
        assert sum(not r["stopped"] for r in a) == info["truncated"]
        return dict(
            seed=SEED,
            step=step,
            updated=int(upd["updated"]),
            **counts,
            **{
                k: info[k]
                for k in ("tokens", "invalid", "truncated", "seconds", "batch_sha")
            },
        )

    last = read(root / "progress.json")["step"] if partial else 400
    with ThreadPoolExecutor(5) as pool:
        rows = list(pool.map(audit, range(301, last + 1)))
    stats = {
        k: sum(r[k] for r in rows)
        for k in (
            "updated",
            "shown",
            "both",
            "active",
            "stalled",
            "invalid",
            "truncated",
            "tokens",
        )
    }
    print(SEED, len(rows), stats, flush=True)
    if partial:
        return
    assert read(root / "complete.json")["plan_sha"] == sha(PLAN)
    meta = root / "model-400.json"
    assert read(root / "verified-400.json") == dict(arm="WW", step=400, meta=sha(meta))
    assert read(meta)["packed"] == sha(root / "model-400.zst")
    buf = StringIO()
    writer = csv.DictWriter(buf, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    dest = RESULTS / f"steps-{SEED}.csv"
    save_text(dest, buf.getvalue(), freeze=True)
    save(
        RESULTS / f"training-{SEED}.json",
        dict(
            seed=SEED,
            steps=sha(dest),
            source=start["source"],
            plan=sha(PLAN),
            model=sha(meta),
            raw=read(meta)["raw"],
            script=sha(HERE / "verify_ww.py"),
            stats=stats,
        ),
        freeze=True,
    )


if __name__ == "__main__":
    verify("--partial" in sys.argv)
