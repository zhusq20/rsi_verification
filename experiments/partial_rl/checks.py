from itertools import product
from design import ARMS, load, schedule, apply
from grade import start, grade


def test():
    for seq in product(["PPPP", "WPWW", "PWWW", "IIII", "WPTW"], repeat=4):
        f = [int(s == "PPPP") for s in seq]
        p = [int(s[1] == "P") for s in seq]
        for a, y in zip(ARMS, [p, p if any(f) else f, f if any(f) else p, f]):
            rows = [dict(id="toy", slot=i, scores=s) for i, s in enumerate(seq)]
            c = apply(rows, a, 1)
            assert [r["reward"] for r in rows] == y
            assert c["active"] == (0 < sum(y) < 4)
            assert abs(sum(r["adv"] for r in rows)) < 1e-6
    qs = load("train")
    assert all(len({q["id"] for q in batch}) == 12 for batch in schedule(qs))
    p = start("train")
    q = qs[0]
    cases = [
        f"print({q['tests'][1][1]!r})",
        "raise RuntimeError",
        "this is not valid python !!!",
    ]
    rows = [dict(id=q["id"], stopped=True, response=c) for c in cases]
    grade(p, rows)
    assert (
        rows[0]["scores"][1] == "P"
        and rows[1]["scores"] == "RRRR"
        and rows[2]["scores"] == "IIII"
    )
    p.stdin.close()
    assert p.wait() == 0
    print("verified 625 groups × 4 rules, order and sandbox")


if __name__ == "__main__":
    test()
