"""Independent scalable examples for the four residual questions, with cross-checks."""

from functools import lru_cache
from itertools import combinations, permutations, product
from math import factorial, prod

MOD = 10**9 + 7


def blackboard(x, values):
    # Insert the largest divisor at any position in a permutation of smaller ones.
    # If at least one smaller divisor precedes it, it leaves the state unchanged.
    s = sorted(values)

    @lru_cache(None)
    def calc(n, a):
        if not n or a == 0:
            return a
        if a < s[0]:
            return a * factorial(n) % MOD
        return ((n - 1) * calc(n - 1, a) + calc(n - 1, a % s[n - 1])) % MOD

    assert 1 <= x <= 100000 and 1 <= len(s) <= 200 and len(set(s)) == len(s)
    assert s[0] >= 1 and s[-1] <= 100000
    return calc(len(s), x)


def blackboard_cases():
    for name, x, s in [
        ("no-op", 37, list(range(811, 1011))),
        ("first-only", 99777, list(range(50001, 50201))),
        ("zero", 96321, list(range(200, 0, -1))),
        (
            "mixed",
            38725,
            [
                23,
                983,
                509,
                1424,
                8912,
                37,
                7998,
                211,
                397,
                1073,
                2309,
                1861,
                207,
                688,
                2546,
                251,
                319,
            ],
        ),
        ("powers", 100000, [2**i for i in range(2, 17)]),
    ]:
        y = blackboard(x, s)
        if name == "no-op":
            assert y == factorial(200) * 37 % MOD
        if name == "zero":
            assert y == 0
        if name == "first-only":
            assert y == factorial(199) * sum(x - v for v in s) % MOD
        if name == "powers":
            assert y == factorial(15) * (x % 4) % MOD
        yield name, f"{len(s)} {x}\n" + " ".join(map(str, s)) + "\n", str(y) + "\n"


def middle(seq):
    n = len(seq)
    assert 2 <= n <= 200000 and n % 2 == 0 and min(seq) > 0 and max(seq) <= 10**9
    x, y = sorted(seq)[n // 2 - 1 : n // 2 + 1]
    return [y if a <= x else x for a in seq]


def median_cases():
    for name, seq in [
        ("separated", [17, 79] * 100000),
        ("all-equal", [811] * 200000),
        ("tied", ([3, 1, 4, 3, 2] * 40000)),
        ("high-first", [97] * 30000 + [9] * 30000),
        ("large-values", [10**9 - (i * 37) % 1237 for i in range(20000)]),
    ]:
        out = middle(seq)
        if name == "separated":
            assert out == [79, 17] * 100000
        if name == "tied":
            assert set(out) == {3}
        if name == "high-first":
            assert out == [9] * 30000 + [97] * 30000
        yield (
            name,
            str(len(seq)) + "\n" + " ".join(map(str, seq)) + "\n",
            "\n".join(map(str, out)) + "\n",
        )


def count_choices(e):
    # Choosing k different powers of one given prime consumes at least 1+...+k.
    return max(i for i in range(e + 1) if i * (i + 1) // 2 <= e)


def operations_cases():
    for name, exponents in [
        ("limit", [(2, 12), (5, 12)]),
        ("near-square", [(3, 14), (5, 7)]),
        ("many", [(2, 6), (3, 3), (5, 2), (7, 1), (11, 1), (13, 1), (17, 1), (19, 1)]),
        ("one-high", [(2, 39)]),
        ("triangular", [(3, 21), (7, 2)]),
        ("boundary", [(2, 27), (3, 5), (5, 2)]),
        ("odd", [(5, 10), (7, 3), (11, 2)]),
    ]:
        v = prod(p**e for p, e in exponents)
        assert 1 <= v <= 10**12
        y = sum(count_choices(e) for p, e in exponents)
        yield name, str(v) + "\n", str(y) + "\n"


def brute_lots(points, k):
    for c in combinations(range(len(points)), k):
        if all(
            sum((x - y) ** 2 for x, y in zip(points[i], points[j], strict=True)) >= 4
            for i, j in combinations(c, 2)
        ):
            return [j + 1 for j in c]
    return [-1]


def paired(t):
    return [(4 * i, y) for i in range(1, t + 1) for y in (4, 5)]


def lots_cases():
    # Mutually distant pairs separated by one unit internally. At most one per pair.
    for name, p, k, out in [
        ("lex", paired(12), 12, list(range(1, 25, 2))),
        ("no-room", paired(15), 16, [-1]),
        ("large", paired(3000), 3000, list(range(1, 6001, 2))),
        ("impossible", paired(3000), 3001, [-1]),
        (
            "choice",
            [(3, 3), (2, 4), (4, 4)] + [(8 + 4 * i, 4) for i in range(11)],
            13,
            list(range(2, 15)),
        ),
        (
            "threshold",
            [(998000 + 2 * i, 8) for i in range(1001)],
            1001,
            list(range(1, 1002)),
        ),
    ]:
        assert 2 <= k <= len(p) <= 6000 and len(set(p)) == len(p)
        assert all(
            1 <= x <= 10**6 and 1 <= y <= 10**6 and x % 2 == (y // 2) % 2 for x, y in p
        )
        if name == "choice":
            assert brute_lots(p, k) == out
        yield (
            name,
            f"{len(p)} {k}\n" + "".join(f"{x} {y}\n" for x, y in p),
            "".join(f"{i}\n" for i in out),
        )


def validate():
    def brute(x, order):
        for v in order:
            x %= v
        return x

    for n in range(1, 8):
        s = [9, 27, 16, 31, 37, 118, 46][:n]
        for x in (1, 13, 99, 292, 955):
            assert blackboard(x, s) == sum(brute(x, w) for w in permutations(s)) % MOD
    assert blackboard(100000, list(range(50000, 50010))) == 279669259
    assert blackboard(82, [22, 11, 6, 5, 13]) == 288
    for n in (2, 4, 6):
        for seq in product(range(1, 4), repeat=n):
            assert middle(seq) == [
                sorted(seq[:i] + seq[i + 1 :])[n // 2 - 1] for i in range(n)
            ]
    for e in range(40):
        possible = {0: 0}
        for i in range(1, e + 1):
            for cost, v in list(possible.items()):
                if cost + i <= e:
                    possible[cost + i] = max(possible.get(cost + i, 0), v + 1)
        assert count_choices(e) == max(possible.values())
    for t in range(2, 8):
        assert brute_lots(paired(t), t) == list(range(1, t * 2 + 1, 2))
        assert brute_lots(paired(t), t + 1) == [-1]


def cases():
    validate()
    data = {}
    for k, fn in (
        (1062, blackboard_cases),
        (3622, median_cases),
        (839, operations_cases),
        (4225, lots_cases),
    ):
        tests = list(fn())
        assert len(tests) == len({x for label, x, y in tests})
        assert all(0 < len(y.encode()) < 1024 * 1024 for _, x, y in tests)
        data[f"train{k}"] = tests
    return data
