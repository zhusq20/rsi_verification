"""Extract only pass masks and initial observable features. No program execution."""

import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

RUNS = Path(__file__).resolve().parents[2] / "runs/full_rl"
SOURCES = {42: "partial-02", 142: "tied-01-s142", 242: "tied-01-s242"}


def batch(job):
    seed, step = job
    folder = RUNS / SOURCES[seed] / "A"
    audit = json.loads((folder / f"audit-{step}.json").read_bytes())
    rows = [
        json.loads(line)
        for line in (folder / f"batch-{step}.jsonl").read_bytes().splitlines()
    ]
    assert len(rows) == len(audit["scores"]) == 48 and audit["step"] == step
    groups = []
    for j in range(0, 48, 4):
        g = rows[j : j + 4]
        assert len({r["id"] for r in g}) == 1
        assert [r["slot"] for r in g] == list(range(4))
        scores = []
        for i, r in enumerate(g):
            assert r["seed"] == seed * 10**6 + 128 * step + j + i
            assert len(r["scores"]) == 4 and len(audit["scores"][j + i]) == 8
            assert r["reward"] == (r["scores"][1] == "P")
            scores.append(r["scores"] + audit["scores"][j + i][4:])
        masks = [
            sum((s[t] == "P") << i for i, s in enumerate(scores)) for t in range(8)
        ]
        # The source trajectories use the second test (index 1) first.
        winners = [r for r in g if r["reward"]]
        distinct = len({r["response"] for r in winners})
        groups.append([masks[1], distinct, [masks[i] for i in (0, 2, 3)], masks[4:]])
    return groups


if __name__ == "__main__":
    with ThreadPoolExecutor(6) as pool:
        result = {}
        for seed in SOURCES:
            result[seed] = list(pool.map(batch, [(seed, j) for j in range(1, 384)]))
            print(seed, len(result[seed]), flush=True)
    Path(sys.argv[1]).write_text(json.dumps(result) + "\n")
