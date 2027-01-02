"""Post hoc counts for the last 100 two-test batches. Read logs only."""

import csv
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RUNS = ROOT / "runs/full_rl"
ARMS = ("WS", "Skip-S", "SS")


def batch_path(seed, arm, step):
    if seed == 42:
        folder = "01-s42/S" if arm == "WS" else f"history01-s42/{arm}"
    else:
        folder = f"repair02-s{seed}/{arm}"
    return RUNS / f"p0-codecontests-replay-{folder}/batch-{step}.jsonl"


def audit(seed):
    table = (
        ROOT
        / "experiments"
        / (
            "history_repair/results/steps.csv"
            if seed == 42
            else f"repair_replication/results/steps-{seed}.csv"
        )
    )
    with table.open() as f:
        log = {(r["arm"], int(r["step"])): r for r in csv.DictReader(f)}
    totals = {}
    order = {}
    for arm in ARMS:
        total = Counter()
        visits, stalled_visits = Counter(), Counter()
        for step in range(301, 401):
            ref = log[arm, step]
            raw = batch_path(seed, arm, step).read_bytes()
            assert hashlib.sha256(raw).hexdigest() == (
                ref.get("sha256") or ref["batch_sha"]
            )
            rows = [json.loads(line) for line in raw.splitlines()]
            assert len(rows) == 128
            batch = Counter()
            for i in range(0, 128, 4):
                group = rows[i : i + 4]
                key = group[0]["id"], group[0]["show"]
                assert all((r["id"], r["show"]) == key for r in group)
                assert key == order.setdefault((step, i), key)
                visits[key] += 1
                shown = sum(r["tests"][0] == "pass" for r in group)
                both = sum(r["tests"] == ["pass", "pass"] for r in group)
                stalled = int(shown == 4 and both == 0)
                stalled_visits[key] += stalled
                batch.update(
                    groups=1,
                    shown=shown,
                    both=both,
                    stalled=stalled,
                    active=int(0 < both < 4),
                    last25_stalled=stalled * (step > 375),
                )
                for r in group:
                    assert r["reward"] == int(r["tests"] == ["pass", "pass"])
                    if r["tests"] != ["pass", "wrong"]:
                        continue
                    # Would pass single-test scoring. Exclude crashes and timeouts.
                    assert r["adv"] == 0 if both == 0 else r["adv"] < 0
                    batch.update(
                        shown_pass_hidden_wrong=1,
                        zero_adv=int(both == 0),
                        negative_adv=int(both > 0),
                        tied_under_both=stalled,
                    )
            for k in ("shown", "both", "active", "stalled"):
                assert batch[k] == int(ref[k])
            total.update(batch)
        assert len(visits) == 800 and set(visits.values()) == {4}
        total.update(
            prompts=len(visits),
            stalled_all_visits=sum(v == 4 for v in stalled_visits.values()),
        )
        totals[arm] = total
    return totals


if __name__ == "__main__":
    results = {s: audit(s) for s in (42, 142, 242)}
    results["142+242"] = {a: results[142][a] + results[242][a] for a in ARMS}
    writer = csv.DictWriter(
        sys.stdout, fieldnames=["seed", "arm", *results[42]["WS"]], lineterminator="\n"
    )
    writer.writeheader()
    for s, arms in results.items():
        for a, counts in arms.items():
            writer.writerow(dict(seed=s, arm=a, **counts))
