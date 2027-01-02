"""Draw a fixed, arm-masked source sample of trained-policy P/W records."""

import ast
import csv
import random
import sys
from samples import questions, samples, contrasts, extract, sha, HERE


def draw():
    qs = questions()
    choices = []
    for m, n, i, s, r in samples(qs):
        if m and any(k == "pair" for k, a, b in contrasts(qs[n], s)):
            choices.append((m, n, i, extract(r)))
    assert len(choices) == 3735
    return random.Random(75231).sample(choices, 60)


def masked():
    qs = questions()
    for j, (m, n, i, c) in enumerate(draw(), 1):
        q = qs[n]
        print(f"## {j} {q['cf_id']} {q['title']}")
        print(str([q["tests"][k] for k in [1, q["b"]]])[:260])
        print(ast.unparse(ast.parse(c)))


def reveal():
    qs = questions()
    notes = (HERE / "notes.txt").read_text().splitlines()
    assert len(notes) == 60
    with (HERE / "review.csv").open("w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["review", "cf_id", "n", "model", "slot", "code_sha256", "note"])
        for j, (m, n, i, c) in enumerate(draw(), 1):
            num, note = notes[j - 1].split(" ", 1)
            assert int(num) == j
            w.writerow([j, qs[n]["cf_id"], n, m, i, sha(c.encode()), note])


if __name__ == "__main__":
    if sys.argv[1:] == ["reveal"]:
        reveal()
    else:
        masked()
