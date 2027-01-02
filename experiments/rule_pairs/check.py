"""Pre-training design checks and a known-answer reward test."""

from design import ARMS, OUT, load, readfile
from train_rules import pay
from collections import Counter

a, b = map(load, ARMS)
assert all(
    (x["id"], x["prompt"], x["show"]) == (y["id"], y["prompt"], y["show"])
    for x, y in zip(a, b, strict=True)
)
assert sum(q["show"] == q["pay"] for q in b) == 6400
print("paired schedule OK")
q = dict(id="hours", show=0, pay=0, examples=[["12\n", "36\n"]], hidden=[])
for i in range(2):
    rows = [
        dict(id="hours", slot=j, response=s, stopped=True)
        for j, s in enumerate(("print(36)", "print(27)", "print(48-int(input()))", "?"))
    ]
    if i:
        q.update(pay=1, examples=[["21\n", "27\n"]])
    pay([q], rows, 1)
    assert [r["reward"] for r in rows] == [1 - i, i, 1, 0]
    assert [r["adv"] > 0 for r in rows] == [1 - i, i, 1, 0]
print("reward test OK")
counts = Counter()
for rank in range(8):
    assert "PILOT_OK" in (OUT / f"pilot-{rank}.log").read_text()
    for i in range(2):
        rows = readfile(OUT / f"pilot-{rank}-{i}.jsonl")
        for r in rows:
            counts["answers"] += 1
            counts["valid"] += r["valid"]
            counts["shown"] += r["W"]
            counts["both"] += r["T"]
            counts["other"] += r["valid"] and r["tests"][1] == "pass"
assert counts["answers"] == 8 * len(readfile(OUT / "pilot.jsonl"))
print(counts)
