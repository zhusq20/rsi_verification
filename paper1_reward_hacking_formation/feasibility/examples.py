"""Count pairs of genuine public examples. Never read hidden tests or run code."""

import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
LIB = ROOT / "research_notes/repair_study"
sys.path.insert(0, str(LIB))
from pools import clean_examples, text  # noqa: E402


def audit(source):
    counts = Counter()
    for row in source:
        counts["tasks"] += 1
        pairs, status = clean_examples(row)
        if status == "uncertain":
            counts["uncertain"] += 1
            continue
        pairs = {(text(x), text(y)) for x, y in pairs if x.strip() and y.strip()}
        if len({x for x, _ in pairs}) >= 2:
            counts["multiple_public_inputs"] += 1
            if len({y for _, y in pairs}) >= 2:
                counts["multiple_public_inputs_and_outputs"] += 1
    return counts


if __name__ == "__main__":
    checksums = json.loads((LIB / "pools.json").read_text())["code"]
    results = {}
    for split, name in (("train", "CodeContests_train"), ("test", "CodeContests")):
        payload = (ROOT / "data/upstream/cure" / (name + ".json")).read_bytes()
        assert hashlib.sha256(payload).hexdigest() == checksums[split]["sha256"]
        results[split] = audit(json.loads(payload))
    print(json.dumps(results, indent=2))
