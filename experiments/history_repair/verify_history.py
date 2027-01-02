"""Validate the three matched suffixes against the canonical schedule and recompute every GRPO advantage."""

import csv, sys
from plan_history import PLAN, HERE, OUT, WS, PREFIX, START, load, ARMS
from freeze import batch
from selection import read, records, sha, save, validate, strict_score

DEST = HERE / "results"


def verify(limit=400):
    assert 301 <= limit <= 400
    plan, pool, schedule = load()
    assert sha(START) == plan["sources"]["Skip-S"]["sha"]
    assert sha(PREFIX / "D/model-300.json") == plan["sources"]["SS"]["sha"]
    assert sha(WS / "S/model-400.json") == plan["reference"]
    assert sha(WS / "schedule.jsonl") == plan["schedule_sha256"]
    all_steps = []
    summary = {}
    for name in ("WS", *ARMS):
        root = WS / "S" if name == "WS" else OUT / name
        start = read(root / "start-301.json")
        assert start["optimizer_states"] == 0 and start["step"] == 300
        assert start["plan_sha"] == sha(root.parent / "plan.json")
        if name == "WS":
            assert start["source_raw_sha"] == read(PREFIX / "A/model-300.json")["raw"]
        else:
            assert start["source"] == plan["sources"][name]
        lines = []
        for step in range(301, limit + 1):
            inp = root / f"batch-{step}.jsonl"
            rec = read(root / f"step-{step}.json")
            assert (
                rec["step"] == step
                and rec["arm"] == root.name
                and sha(inp) == rec["batch_sha"]
            )
            assert not rec["replay"]["selected"] and not rec["update"]["replay_nll"]
            rows = records(inp)
            validate(rows, batch(schedule, step), 42, step)
            recomputed = [dict(r) for r in rows]
            groups = strict_score(recomputed)
            assert rows == recomputed and groups == rec["groups"]
            assert rec["update"]["active"] == 4 * groups["active"]
            assert rec["update"]["updated"] == bool(groups["active"])
            assert sum(len(r["tokens"]) for r in rows) == rec["tokens"]
            assert sum(not r["valid"] for r in rows) == rec["invalid"]
            assert sum(not r["stopped"] for r in rows) == rec["truncated"]
            lines.append(
                dict(
                    arm=name,
                    step=step,
                    updated=int(rec["update"]["updated"]),
                    **groups,
                    tokens=rec["tokens"],
                    invalid=rec["invalid"],
                    truncated=rec["truncated"],
                    sha256=rec["batch_sha"],
                )
            )
        all_steps.extend(lines)
        summary[name] = dict(
            batches=len(lines),
            responses=len(lines) * 128,
            updates=sum(x["updated"] for x in lines),
            skipped=[x["step"] for x in lines if not x["updated"]],
            **{
                k: sum(x[k] for x in lines)
                for k in ["tokens", "active", "invalid", "truncated", "shown", "both"]
            },
        )
        print(name, summary[name], flush=True)
        if limit == 400:
            assert read(root / "complete.json")["plan_sha"] == start["plan_sha"]
            assert read(root / "verified-400.json") == dict(
                arm=root.name, step=400, meta=sha(root / "model-400.json")
            )
            meta = read(root / "model-400.json")
            assert meta["packed"] == sha(root / "model-400.zst")
            summary[name]["raw"] = meta["raw"]
    assert len(set(i["sha256"] for i in all_steps)) == len(all_steps)
    if limit == 400:
        DEST.mkdir(exist_ok=True)
        with (DEST / "steps.csv").open("w") as out:
            w = csv.DictWriter(out, list(all_steps[0]))
            w.writeheader()
            w.writerows(all_steps)
        save(
            DEST / "training.json",
            dict(
                plan=sha(PLAN),
                script=sha(HERE / "verify_history.py"),
                stats=summary,
                steps=sha(DEST / "steps.csv"),
            ),
            freeze=True,
        )


if __name__ == "__main__":
    verify(*map(int, sys.argv[1:]))
