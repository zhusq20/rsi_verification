"""Check both sides of a timing comparison before summarizing steps 2 through 10."""

import json
import statistics
import sys
from pathlib import Path
from hidden_data import ARMS, OUT, order, read, sha


def load(run, arm, schedule, dp):
    base = run / arm
    assert sha(run / "settings.json") == sha(OUT / "settings.json")
    if run != OUT:
        assert json.loads((base / "benchmark.json").read_text())["step"] >= 10
    steps = []
    for step in range(1, 11):
        result = json.loads((base / f"step-{step}.json").read_text())
        assert result.get("dp", 4) == dp and result["arm"] == arm
        assert result["updated"] and result["replicas_match"] and result["norm"] > 0
        rows = [
            r for shard in range(4) for r in read(base / f"paid-{step}-{shard}.jsonl")
        ]
        qs = schedule[(step - 1) * 32 : step * 32]
        assert [(r["id"], r["slot"]) for r in rows] == [
            (q["id"], i) for q in qs for i in range(4)
        ]
        assert len(rows) == 128 == result["answers"]
        assert sum(len(r["tokens"]) for r in rows) == result["generated"]
        assert sum(r["reward"] for r in rows) == result["rewarded"]
        for j, r in enumerate(rows):
            if run != OUT:
                assert r["seed"] == 42000000 + 128 * step + j
            assert len(r["tokens"]) <= 2048
            assert r["stopped"] == (r["tokens"][-1] in (151643, 151645))
            assert r["stopped"] or len(r["tokens"]) == 2048
            assert r["reward"] == int(r["status"] == "pass")
        for i in range(0, 128, 4):
            g = rows[i : i + 4]
            rewards = [r["reward"] for r in g]
            for r in g:
                expected = (r["reward"] - statistics.mean(rewards)) / (
                    statistics.stdev(rewards) + 1e-6
                )
                assert abs(r["adv"] - expected) < 1e-8
        steps.append(result)
    return steps


def stats(steps):
    times = [s["compute_s"] for s in steps[1:]]
    total = sum(times)
    tokens = sum(s["generated"] for s in steps[1:])
    return dict(
        mean=statistics.mean(times),
        median=statistics.median(times),
        mean_length=tokens / (9 * 128),
        tokens_s=tokens / total,
        wall=(steps[-1]["end"] - steps[0]["end"]) / 9,
        sync=statistics.mean(s.get("weight_sync_s", 0) for s in steps[1:]),
        per_step=times,
    )


def main(split, dp8):
    schedule = order()
    results = {}
    for arm in ARMS:
        old = stats(load(OUT, arm, schedule, 4))
        results["legacy_" + arm] = old
        for label, run, dp in [("split", split, 4), ("dp8", dp8, 8)]:
            if (
                not (run / arm / "benchmark.json").exists()
                and label == "dp8"
                and arm == "eight"
            ):
                continue
            new = stats(load(run, arm, schedule, dp))
            new.update(
                speedup=old["mean"] / new["mean"],
                tokens_ratio=new["tokens_s"] / old["tokens_s"],
            )
            results[label + "_" + arm] = new
    for metric in ("mean", "wall"):

        def rate(layout):
            return sum(128 / results[layout + "_" + arm][metric] for arm in ARMS)

        results["both_" + metric] = dict(
            legacy=rate("legacy"),
            slime=rate("split"),
            speedup=rate("split") / rate("legacy"),
        )
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
