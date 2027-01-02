"""Legal scale inputs for arithmetic and dynamic programming tasks.

These generators produce typed inputs first. A separate solution reads the
formatted string in the same restricted interpreter as the candidate.
"""

from collections import Counter
from itertools import combinations, product
from math import gcd, lcm
from random import Random

MOD = 998244353
BIG = 10**9


def line(seq):
    return " ".join(map(str, seq)) + "\n"


def matrix(seq):
    return "".join(line(x) for x in seq)


def out(n):
    return str(n) + "\n"


def idols():
    rng = Random(291)
    for kind, n, src in (
        ("interior", 69, [4, 8, 9, 14, 47, 66]),
        ("largest-left", 102, [44, 45, 91]),
        ("pair", 100000, [4, 99998]),
        ("middle", 99999, [50002]),
        ("dense", 100000, list(range(1, 100001))),
        ("scattered", 100000, sorted(rng.sample(range(1, 100001), 33771))),
    ):
        assert (
            1 <= len(src) <= n <= 100000
            and 1 <= src[0] <= src[-1] <= n
            and sorted(set(src)) == src
        )
        ans = max(
            [src[0] - 1, n - src[-1]] + [(y - x) // 2 for x, y in zip(src, src[1:])]
        )
        yield kind, line((n, len(src))) + line(src), out(ans)


def lcm_sum(a):
    count = Counter(a)
    v = sum(x * k * (k - 1) // 2 for x, k in count.items())
    v += sum(lcm(x, y) * count[x] * count[y] for x, y in combinations(count, 2))
    return v % MOD


def pairs():
    rng = Random(321)
    pool = [1, 2, 3, 6, 12, 16, 24, 36, 360, 999999, 1000000] + rng.sample(
        range(750000, 999995), 87
    )
    for kind, a in (
        ("modulus", [999983, 999979, 999961, 999953, 999999, 1000000, 1000000]),
        ("overlap", [6, 6, 10, 14, 21, 35, 70, 105, 210, 1, 1, 1]),
        ("mixed-211", rng.choices(pool, k=211)),
        ("constant", [999983] * 200000),
        ("two-coprime", [999983, 1000000] * 99999),
        ("multiplicities", rng.choices(pool, k=200000)),
    ):
        assert 1 <= len(a) <= 200000 and 1 <= min(a) <= max(a) <= 1000000
        value = lcm_sum(a)
        if len(a) <= 256:
            assert value == sum(x * y // gcd(x, y) for x, y in combinations(a, 2)) % MOD
        yield kind, out(len(a)) + line(a), out(value)


def pack_value(cap, items):
    # Minimize weight for each value. The value sum is at most 10,000.
    dp = [0]
    for v, w in items:
        before = len(dp)
        dp.extend([cap + 1] * v)
        for i in range(before - 1, -1, -1):
            if dp[i] + w < dp[i + v]:
                dp[i + v] = dp[i] + w
    return max(i for i, t in enumerate(dp) if t <= cap)


def pack_weight(cap, items):
    # All the large weights in this family are integer multiples of a
    # common scale. The resulting weight indices are at most a few thousand.
    u = gcd(*(w for v, w in items))
    cap = min(cap // u, sum(w // u for v, w in items))
    assert cap <= 50000
    dp = [0] * (cap + 1)
    for v, w in items:
        w //= u
        for j in range(cap, w - 1, -1):
            dp[j] = max(dp[j], dp[j - w] + v)
    return dp[-1]


def pack_brute(cap, items):
    return max(
        sum(v for v, w in choice)
        for i in range(len(items) + 1)
        for choice in combinations(items, i)
        if sum(w for v, w in choice) <= cap
    )


def bags(narrow):
    rng = Random(724 if narrow else 1527)
    small = [
        ("rare-fit", 165, [(31, 87), (40, 85), (17, 11), (5, 39), (44, 81), (73, 159)]),
        ("same-weight", 219, [(52, 110), (16, 110), (36, 110), (61, 110)]),
        ("ratio", 50, [(30, 10), (50, 20), (60, 30)]),
        ("empty", 117, [(100, 118), (12, 980), (35, 155)]),
    ]
    if narrow:
        tests = small + [
            ("huge-capacity", 10**9, [(100, 10**7)] * 100),
            ("weight-limit", 500000000, [(i, 10**7) for i in range(1, 101)]),
            (
                "mixed-large",
                222222229,
                [(rng.randint(1, 100), rng.randint(1, 10**7)) for _ in range(100)],
            ),
            (
                "tiny-value",
                7654321,
                [(1, rng.randint(300, 300000)) for _ in range(100)],
            ),
        ]
    else:
        # https://judge.u-aizu.ac.jp/onlinejudge/description.jsp?id=DPL_1_H&lang=en
        # The plain-text rendering of 10^15 in the dataset loses the superscript.
        tests = small + [
            (
                "many-items",
                987,
                [(rng.randint(1, 1015), rng.randint(1, 110)) for _ in range(40)],
            ),
            ("equal-large", 10**15, [(10**15 - i, 10**14) for i in range(40)]),
            ("fit-all-large", 10**15, [(10**15, 10**13) for _ in range(40)]),
            (
                "scaled-large",
                10**15 - 1,
                [
                    (rng.randint(1, 10**15), rng.randint(1, 95) * 10**12)
                    for _ in range(40)
                ],
            ),
            (
                "almost-large",
                10**15 - 1,
                [(10**15, 10**15), (2, 10**14), (10**14 - 2, 8 * 10**14)],
            ),
        ]
    for name, w, a in tests:
        nlim, vlim, wlim, clim = (
            (100, 100, 10**7, 10**9) if narrow else (40, 10**15, 10**15, 10**15)
        )
        assert 1 <= len(a) <= nlim and 1 <= w <= clim
        assert all(1 <= v <= vlim and 1 <= s <= wlim for v, s in a)
        v = pack_value(w, a) if narrow else pack_weight(w, a)
        if len(a) <= 14:
            assert v == pack_brute(w, a)
        yield name, line((len(a), w)) + matrix(a), out(v)


def cakes():
    rng = Random(1950)

    def seq(n):
        return [rng.randint(1, 10**10) for _ in range(n)]

    for kind, k, x, y, z in (
        ("duplicates", 15, [9, 9, 10], [7, 8, 7], [10, 10, 12, 13]),
        ("singleton", 33, [1], seq(23), seq(3)),
        ("all", 154, seq(7), seq(11), seq(2)),
        ("billion-ties", 3000, [10**10] * 1000, [10**10 - 5] * 1000, [1] * 1000),
        (
            "billion-order",
            3000,
            list(range(1, 1001)),
            list(range(500, 1500)),
            list(range(1, 1001)),
        ),
        ("billion-random", 3000, seq(1000), seq(1000), seq(1000)),
    ):
        from heapq import merge

        def join(a, b):
            from itertools import islice

            a = sorted(a, reverse=True)

            def sums(v):
                for u in a:
                    yield u + v

            return list(islice(merge(*(sums(v) for v in b), reverse=True), k))

        assert all(
            1 <= len(a) <= 1000 and min(a) > 0 and max(a) <= 10**10 for a in (x, y, z)
        )
        assert 1 <= k <= min(3000, len(x) * len(y) * len(z))
        ans = join(join(x, y), z)
        if len(x) * len(y) * len(z) <= 20000:
            assert ans == sorted((sum(t) for t in product(x, y, z)), reverse=True)[:k]
        yield (
            kind,
            line((len(x), len(y), len(z), k)) + line(x) + line(y) + line(z),
            "".join(map(out, ans)),
        )


def cheapest(ma, mb, a):
    # Retain nonempty subsets only. A zero accumulated discrepancy is a solution.
    cost = {}
    for u, v, w in a:
        delta = u * mb - v * ma
        new = {delta: w}
        for d, c in cost.items():
            new[d + delta] = min(new.get(d + delta, 10**9), c + w)
        for d, c in new.items():
            cost[d] = min(cost.get(d, 10**9), c)
    return cost.get(0, -1)


def ratios():
    rng = Random(2065)

    def seq(n):
        return [
            (rng.randint(1, 10), rng.randint(1, 10), rng.randint(1, 100))
            for _ in range(n)
        ]

    for name, p, q, a in (
        ("needs-four", 1, 1, [(4, 1, 21), (3, 4, 3), (2, 3, 4), (3, 4, 1), (2, 2, 88)]),
        ("finite", 3, 2, seq(14)),
        ("combination", 7, 9, seq(40)),
        ("imbalanced", 10, 1, [(10, 2, 3)] * 40),
        ("exactly-one", 9, 10, [(6, 3, 8)] * 39 + [(9, 10, 100)]),
        ("duplicates", 1, 1, [(1, 10, 100)] * 23 + [(9, 1, 88)] * 17),
        ("rich", 5, 7, seq(40)),
    ):
        assert (
            1 <= len(a) <= 40 and gcd(p, q) == 1 and 1 <= min(p, q) <= max(p, q) <= 10
        )
        assert all(1 <= u <= 10 and 1 <= v <= 10 and 1 <= w <= 100 for u, v, w in a)
        ans = cheapest(p, q, a)
        if len(a) <= 14:
            possible = [
                sum(c for _, _, c in s)
                for i in range(1, len(a) + 1)
                for s in combinations(a, i)
                if q * sum(u for u, _, _ in s) == p * sum(v for _, v, _ in s)
            ]
            assert ans == min(possible, default=-1)
        yield name, line((len(a), p, q)) + matrix(a), out(ans)


def angles():
    for a in range(1, 180):
        yield "angle-" + str(a), out(a), out(360 // gcd(360, a))


def cards():
    rng = Random(2221)
    for name, a in (
        ("single-repeat", [31, 31, 11, 12, 13, 14, 15]),
        ("three-types", [17, 19, 31, 17, 19, 17, 31, 17, 19]),
        ("block", [27] * 99999),
        ("unique", list(range(1, 100000))),
        ("even-distinct", list(range(1, 99999)) + [19]),
        ("frequent", rng.choices(range(1, 6789), k=99999)),
    ):
        assert 3 <= len(a) <= 10**5 and len(a) % 2 and min(a) > 0 and max(a) <= 10**5
        u = len(set(a))
        yield name, out(len(a)) + line(a), out(u - int(u % 2 == 0))


def boxes():
    rng = Random(2283)
    for name, k, a in (
        ("both-excess", 37, [111, 114, 109, 99, 39, 81, 92]),
        ("peaks", 9, [0, 17, 5, 3, 11, 1, 0, 11, 0]),
        ("large-sum", 0, [BIG] * 100000),
        ("alternating", BIG - 33, [BIG, 5] * 50000),
        ("plateau", BIG, [BIG] * 99999),
        ("arbitrary", 711107731, [rng.randint(0, BIG) for _ in range(100000)]),
    ):
        assert 2 <= len(a) <= 10**5 and 0 <= min(a) <= max(a) <= BIG and 0 <= k <= BIG
        keep = last = 0
        for x in a:
            last = min(k - last, x)
            keep += last
        yield name, line((len(a), k)) + line(a), out(sum(a) - keep)


def bottles():
    for a, b in [(1, 1000), (1000, 1), (927, 841), (499, 250), (500, 250), (252, 251)]:
        for x in (17, 501, 1500, 7501, 19499, 19500, 20000):
            ans = min(
                a * i + b * j
                for i in range(21)
                for j in range(41)
                if 1000 * i + 500 * j >= x
            )
            yield f"prices-{a}-{b}-{x}", line((a, b, x)), out(ans)


def buttons():
    rng = Random(4030)
    for name, data in (
        ("zero", [(0, 1), (0, 10000), (0, 17), (0, 83)]),
        ("carries", [(51, 20), (91, 20), (61, 20), (91, 20)]),
        ("almost-max", [(BIG - i, BIG) for i in range(100000)]),
        ("exact", [(BIG, 1), (8, 4)] * 50000),
        (
            "diverse",
            [(rng.randint(0, BIG), rng.randint(1, BIG)) for _ in range(100000)],
        ),
        ("large-offset", [(1, BIG), (2, BIG)] * 50000),
    ):
        assert 1 <= len(data) <= 100000 and all(
            0 <= a <= BIG and 1 <= b <= BIG for a, b in data
        )
        total = 0
        for a, b in reversed(data):
            total += (-a - total) % b
        yield name, out(len(data)) + matrix(data), out(total)
