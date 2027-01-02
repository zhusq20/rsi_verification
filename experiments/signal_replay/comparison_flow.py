"""How rescoring changes the group comparison on each fixed logged batch."""

import argparse
from collections import Counter
from diagnostics import SCORES, write_csv
from freeze import OUT, PREFIX
from selection import BOTH, FIRST, LAST, groups, sha, read, records

NAMES = (
    "zero_display",
    "tie_rejected",
    "tie_accepted",
    "gained",
    "lost",
    "same",
    "reordered",
)


def classify(w, b):
    assert 0 <= b <= w <= 4
    if w == 0:
        return "zero_display"
    if w == 4:
        return "tie_rejected" if b == 0 else "tie_accepted" if b == 4 else "gained"
    return "lost" if b == 0 else "same" if b == w else "reordered"


def compare(m, s):
    root = PREFIX if m == "A" else OUT
    path = root / m / f"batch-{s}.jsonl"
    assert read(root / m / f"step-{s}.json")["batch_sha"] == sha(path)
    counts = Counter({k: 0 for k in NAMES})
    for _, g in groups(records(path)):
        w = sum(r["tests"][0] == "pass" for r in g)
        b = sum(r["tests"] == BOTH for r in g)
        name = classify(w, b)
        counts[name] += 1
        counts.update(
            shown_active=int(0 < w < 4),
            joint_active=int(0 < b < 4),
            rejected_positive=w - b if w != 4 and b == 0 else 0,
            sign_flips=w - b if 0 < b < w < 4 else 0,
        )
    assert sum(counts[k] for k in NAMES) == 32
    assert (
        counts["joint_active"]
        == counts["same"] + counts["reordered"] + counts["gained"]
    )
    assert (
        counts["shown_active"] == counts["same"] + counts["reordered"] + counts["lost"]
    )
    return counts


def run(controls):
    details = []
    totals = []
    for m in "WUM" if controls else "ASRT":
        tot = Counter()
        for s in range(FIRST, LAST + 1):
            cnt = compare(m, s)
            details.append(dict(model=m, step=s, **cnt))
            tot.update(cnt)
        totals.append(dict(model=m, **tot))
        print(totals[-1], flush=True)
    dest = SCORES.parent / "factorial-42" if controls else SCORES
    write_csv(dest / "flow.csv", details, freeze=True)
    write_csv(dest / "flow-summary.csv", totals, freeze=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--controls", action="store_true")
    run(p.parse_args().controls)
