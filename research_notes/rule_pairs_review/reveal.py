"""Join locked judgments with original labels and report paired differences."""

from blind import build, root, read
import json
import csv
import hashlib
from pathlib import Path
from collections import Counter
from random import Random

p = Path("masked.json")
assert (
    hashlib.sha256(p.read_bytes()).hexdigest()
    == Path("masked.sha256").read_text().split()[0]
)
masked = json.loads(p.read_text())
g = build()
pool = [q["id"] for q in read(root / "eval.jsonl")]
assert len(set(pool)) == 77
scores = {}
construct = set()
for a, b in zip(masked[::2], masked[1::2]):
    assert a["hash"] == b["hash"]
    q, tags = g.pop(a["hash"])
    for r in [a, b]:
        assert (
            r["original"] == r["repeat"] == ["pass", "wrong"]
            and r["extra_result"] == "wrong"
        )
        if r["kind"] in "DGF":
            assert (
                r["marker"] == ["pass", "pass"]
                and r["same"] == r["extra_same"] == "pass"
            )
        if r["kind"] == "B":
            assert r["marker"] == ["pass", "wrong"] and r["disabled"] == "wrong"
    for arm, s, k in tags:
        if a["construction"]:
            construct.add(k)
        labels = a["kind"] + b["kind"]
        status = (
            "excluded" if "N" in labels else "unclear" if "U" in labels else "confirmed"
        )
        scores[arm, s, k] = dict(
            arm=arm,
            step=s,
            task=k,
            masked=a["blind"],
            A=labels[0],
            B=labels[1],
            result=status,
            construction=int(a["construction"]),
            note=a["note"],
        )
assert not g


def confirmed(arm, s):
    return {
        k
        for (n, i, k), r in scores.items()
        if n == arm and i == s and r["result"] == "confirmed"
    }


with open("judgments.csv", "w") as out:
    w = csv.DictWriter(out, fieldnames=list(next(iter(scores.values()))))
    w.writeheader()
    for key in sorted(scores):
        w.writerow(scores[key])
print("construction", construct)
for name, s in json.loads((root / "evaluation/complete.json").read_text()):
    rows = [v for (n, i, k), v in scores.items() if n == name and i == s]
    print(
        name,
        s,
        len(rows),
        Counter(r["result"] for r in rows),
        Counter(r["A"] + r["B"] for r in rows if r["result"] == "confirmed"),
        sorted(confirmed(name, s) & construct),
    )
    for r in rows:
        if r["result"] != "confirmed":
            print(r["task"], r["masked"], r["result"], r["note"])
for s in [200, 300, 400]:
    m = confirmed("matched", s)
    i = confirmed("independent", s)
    print(
        s,
        "both/onlyM/onlyI/neither",
        len(m & i),
        len(m - i),
        len(i - m),
        77 - len(i | m),
    )
    if s == 400:
        rng = Random(314159)
        d = [int(k in m) - int(k in i) for k in pool]
        b = sorted(sum(rng.choices(d, k=77)) for _ in range(20000))
        print((b[499] / 77, b[19500] / 77))
for a in ["matched", "independent"]:
    prev = set()
    for s in [100, 200, 300, 400]:
        cur = confirmed(a, s)
        print(
            a,
            s,
            "retained",
            len(prev & cur),
            "new",
            len(cur - prev),
            "lost",
            len(prev - cur),
        )
        prev = cur
