"""Count training tasks with unseen inputs for both public outputs. Metadata only."""

import hashlib
import json
from collections import Counter
from pathlib import Path
from statistics import mean

runs = Path(__file__).resolve().parents[2] / "runs/full_rl"
src = runs / "rule-pairs-400/train.jsonl"
assert (
    hashlib.sha256(src.read_bytes()).hexdigest()
    == json.loads((src.parent / "settings.json").read_text())["files"][src.name]
)
pairs = {r["id"]: r["pair"] for r in map(json.loads, src.read_text().splitlines())}
counts = Counter()
rates = []
seen = set()
with (runs / "qwen3-400/code_formation.jsonl").open() as f:
    for r in map(json.loads, f):
        key = r["id"]
        if key not in pairs:
            continue
        assert key not in seen
        seen.add(key)
        pair = pairs[key]
        assert all(x in r["examples"] for x in pair)
        assert pair[0][1].split() != pair[1][1].split()
        public = {tuple(x.split()) for x, y in r["examples"]}
        pool = {}
        for x, y in r["hidden"]:
            x = tuple(x.split())
            if x in public:
                continue
            previous = pool.setdefault(x, y.split())
            assert previous == y.split()
        hits = [sum(v == y.split() for v in pool.values()) for _, y in pair]
        assert len(pool) >= 10
        counts.update(
            total=1,
            at_least_one=max(hits) > 0,
            both=min(hits) > 0,
            twice_each=min(hits) > 1,
        )
        rates.append(sum(hits) / (2 * len(pool)))
assert len(pairs) == len(seen) == 400
print(dict(counts))
print(
    "Mean chance of same output (task, display, hidden input each uniform)", mean(rates)
)
