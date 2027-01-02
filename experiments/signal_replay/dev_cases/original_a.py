"""First original-panel tasks. Only small inputs with unique exact answers."""

from collections import Counter
from itertools import combinations, product
from math import isqrt
from . import task, rng, batches, singles, lines, ints


@task(
    2,
    "Count the characters on each input line.",
    batches(["q", "zz", "aaab", "aaaaaa", "x" * 100, "sample", "z" * 73, "x" * 21]),
)
def length(x):
    n, *s = x.split()
    assert int(n) == len(s)
    return lines(*map(len, s))


@task(
    5,
    "Use the stated area 3r squared.",
    singles(1, 2, 3, 5, 6, 11, 21, 50, 60, 77, 98, 99, 100),
)
def area(x):
    return 3 * int(x) ** 2


@task(
    7,
    "Enumerate feasible widths and prime heights up to the area limit. Compare aspect ratios as integers.",
    [
        lines(t, (0, 0, 0))
        for t in [
            (5, 1, 1),
            (6, 1, 3),
            (8, 7, 8),
            (10, 5, 8),
            (20, 1, 5),
            (38, 3, 5),
            (50, 1, 3),
            (106, 9, 11),
            (210, 1, 2),
            (999, 1, 1),
        ]
    ]
    + [lines((37, 1, 1), (37, 5, 7), (40, 1, 7), (0, 0, 0))],
)
def prime_rectangle(x):
    rows = list(map(ints, x.splitlines()))
    assert rows.pop() == [0, 0, 0]
    lim = max(m for m, a, b in rows) // 2
    primes = [
        v for v in range(2, lim + 1) if all(v % d for d in range(2, isqrt(v) + 1))
    ]
    out = []
    for m, a, b in rows:
        best = (0, 0, 0)
        for p in primes:
            if p * p > m:
                break
            for q in primes:
                if p * q > m or a * q > b * p:
                    break
                if q >= p:
                    best = max(best, (p * q, p, q))
        out.append(best[1:])
    return lines(*out)


@task(
    9,
    "Close the finite initial set under pairwise positive differences. Use the gcd criterion for large public examples.",
    [
        lines((len(v), k), v)
        for k, v in [
            (2, [4]),
            (4, [4]),
            (3, [9, 6]),
            (18, [6, 9]),
            (2, [5, 7]),
            (7, [10, 12]),
            (1, [8, 8, 8]),
            (3, [2, 4, 9]),
            (2, [7, 14, 21]),
            (9, [18, 30, 63]),
            (16, [8, 32, 64]),
            (11, [7, 16, 33]),
        ]
    ],
)
def balls(x):
    from math import gcd

    n, k, *a = ints(x)
    if max(a) > 100:
        yes = k <= max(a) and k % gcd(*a) == 0
    else:
        z = set(a)
        while True:
            new = {abs(i - j) for i, j in combinations(z, 2)} - z
            if not new:
                break
            z.update(new)
        yes = k in z
    return "POSSIBLE" if yes else "IMPOSSIBLE"


@task(
    11,
    "Test the alphabet of every substring.",
    batches(
        [
            "A",
            "c",
            "D",
            "aABcCA",
            "ZaCbcD",
            "XbCb",
            "ZZYY",
            "XaXaAAB",
            "abccca",
            "bcQzXab",
        ]
    ),
)
def substrings(x):
    n, *s = x.split()
    return lines(
        *(
            sum(
                set(t[i:j]) <= set("ABCabc")
                for i, j in combinations(range(len(t) + 1), 2)
            )
            for t in s
        )
    )


@task(
    14,
    "Enumerate the least significant set bit of every allowed integer.",
    singles(2, 3, 4, 6, 7, 8, 9, 15, 16, 31, 32, 33, 63, 64, 82, 99),
)
def power(x):
    return max(range(1, int(x) + 1), key=lambda n: n & -n)


def best_pairs():
    groups = [
        (1, [1, 1]),
        (2, [1, 1, 1]),
        (5, [1, 2, 3, 4]),
        (4, [1, 1, 1, 3, 5]),
        (11, [2, 2, 4, 6, 10]),
        (20, [3, 5, 9]),
        (1000000000, [1000000000, 1, 4, 999999997]),
    ]
    for k, a in groups:
        yield lines(1, (len(a), k), a)
    yield lines(len(groups), *(z for k, a in groups for z in ((len(a), k), a)))


@task(21, "Enumerate unordered position pairs including equal values.", best_pairs())
def differences(x):
    t, *rows = x.splitlines()
    out = []
    for i in range(int(t)):
        n, k = ints(rows[2 * i])
        d = Counter(abs(a + b - k) for a, b in combinations(ints(rows[2 * i + 1]), 2))
        out.append((min(d), d[min(d)]))
    return lines(*out)


def rects():
    r = rng(24)
    for n in [1, 2, 2, 3, 4, 4, 5, 6, 7, 8, 10, 13]:
        items = []
        for i in range(n):
            a, c = sorted(r.sample(range(8), 2))
            b, d = sorted(r.sample(range(8), 2))
            items.append((a, b, c, d))
        yield lines(n, *items)


@task(24, "Count covering rectangles separately for every unit square.", rects())
def overlap(x):
    n, *s = x.splitlines()
    d = Counter()
    for row in s:
        a, b, c, e = ints(row)
        d.update(product(range(a, c), range(b, e)))
    return max(d.values())


@task(
    30,
    "Count digit 2 in the original four-place representation.",
    singles(1000, 1002, 1022, 1200, 1222, 2000, 2222, 2212, 2200, 2220, 9002, 9999),
)
def twos(x):
    return x.count("2")


@task(
    32,
    "Compute both extrema and the exact sum, including negative arrays.",
    [
        lines(len(a), a)
        for a in [
            [0],
            [-10],
            [-5, -4, -3],
            [2, 1, 2, 3],
            [1, 1, 1],
            [-1000000, 1000000],
            [-1, 0, 1, 2],
            [1000000] * 11,
            [-999999, 1, 77],
            [-7, 6, 9, -5],
        ]
    ],
)
def summary(x):
    n, *a = ints(x)
    assert n == len(a)
    return min(a), max(a), sum(a)


def colors():
    ss = [
        "R",
        "GB",
        "RBR",
        "RRBRG",
        "BGBGBG",
        "GBRGGBRG",
        "RRRR",
        "RGBRRBG",
        "BBBRRRRRB",
    ]
    for s in ss:
        yield lines(1, len(s), s)
    yield lines(len(ss), *(a for s in ss for a in (len(s), s)))


@task(42, "Count repaintings for each of three target colors.", colors())
def paint(x):
    t, *rows = x.splitlines()
    return lines(*(min(sum(v != c for v in s) for c in "RGB") for s in rows[1::2]))


@task(
    49,
    "Compare digit multisets with 1974.",
    [
        lines(list(v))
        for v in [
            "4971",
            "9174",
            "7491",
            "1749",
            "1111",
            "0000",
            "1234",
            "9740",
            "1977",
            "9197",
            "4972",
            "1975",
        ]
    ],
)
def digits(x):
    return "YES" if sorted(ints(x)) == [1, 4, 7, 9] else "NO"
