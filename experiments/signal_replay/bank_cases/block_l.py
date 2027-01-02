"""Additional small instances for tasks 4039–4446."""

from bisect import bisect_right
from decimal import Decimal
from itertools import combinations, product
from . import arrays, cases, draw, ints, lines, task


@task(
    4039,
    "Choose the smaller positive summand explicitly and reject equal summands.",
    cases(1, 2, 3, 4, 5, 6, 8, 11, 16, 19, 22, 37, 41, 58, 64, 90, 101, 234, 943, 1024),
)
def distinct_pairs(x):
    n = int(x)
    return sum(a < n - a for a in range(1, n))


@task(
    4053,
    "Check the rule only for even values, including numbers divisible by both options.",
    arrays(
        [
            (1,),
            (2,),
            (6,),
            (10,),
            (30,),
            (5, 3, 7),
            (6, 7, 10),
            (8, 3, 11),
            (1, 9, 7, 20),
            (10, 22),
            (30, 40, 42),
            (10, 60, 14),
            (12, 22, 55),
            (1000, 1000, 999),
        ]
    ),
)
def even(x):
    n, *a = ints(x)
    return (
        "APPROVED"
        if all(v % 3 == 0 or v % 5 == 0 for v in a if v % 2 == 0)
        else "DENIED"
    )


def missing():
    for v in (1, 5, 10, 78, 100):
        for excluded in (
            [],
            [v],
            list(range(1, 101)),
            list(range(max(1, v - 3), min(v + 4, 101))),
        ):
            yield lines((v, len(excluded)), excluded)


@task(
    4079,
    "Try all possible nearest values from zero through 101, ordering by absolute distance and then by signed value.",
    missing(),
)
def nearest(x):
    v, n, *a = ints(x)
    assert len(a) == n
    return min(set(range(102)) - set(a), key=lambda i: (abs(i - v), i))


@task(
    4080,
    "Complete the nine allowed pairs and try each possible third factor.",
    cases(*product(range(1, 4), repeat=2)),
)
def odd(x):
    a, b = ints(x)
    return "Yes" if any((a * b * t) % 2 for t in (1, 2, 3)) else "No"


@task(
    4092,
    "Accumulate the triangular sum in order. Twice the modulus always supplies a finite search bound.",
    cases(
        1,
        2,
        3,
        4,
        5,
        6,
        7,
        8,
        9,
        10,
        11,
        12,
        15,
        18,
        19,
        20,
        25,
        28,
        31,
        32,
        36,
        42,
        63,
        72,
        83,
        98,
        120,
    ),
)
def triangular(x):
    n = int(x)
    if n > 100000000:
        raise NotImplementedError
    total = 0
    for i in range(1, 2 * n + 1):
        total += i
        if total % n == 0:
            return i
    raise AssertionError


@task(
    4120,
    "Use the first character of each word in the original order and convert to uppercase.",
    cases(*product(("one", "green", "a"), ("two", "camel"), ("blue", "tree", "car"))),
)
def initials(x):
    return "".join(s[0].upper() for s in x.split())


@task(
    4171,
    "Try every possible top-left cell and test the lower and right edges.",
    [
        lines(n, h, w)
        for n in (1, 2, 4, 6, 10)
        for h, w in ((1, 1), (n, n), (1, n), (n, 1), (n // 2 + 1, 1))
    ],
)
def locations(x):
    n, h, w = ints(x)
    return sum(i + h <= n and j + w <= n for i, j in product(range(n), repeat=2))


@task(
    4186,
    "Complete the set of 64 legal strings and sum their six digits.",
    cases(*[f"{k:06b}" for k in range(64)]),
)
def accepted(x):
    return sum(map(int, x.strip()))


def points():
    rng = draw(4242)
    for n in range(2, 14):
        yield lines(n, *[(rng.randint(1, 12), rng.randint(1, 15)) for _ in range(n)])
    yield lines(2, (3, 3), (3, 3))
    yield lines(3, (1, 1), (10**9, 10**9), (1, 10**9))


@task(
    4242,
    "Check the Manhattan distance for each unordered pair of points, including coincident ones.",
    points(),
)
def distances(x):
    n, *rows = x.splitlines()
    if int(n) > 350:
        raise NotImplementedError
    return max(
        abs(i - u) + abs(j - v) for (i, j), (u, v) in combinations(map(ints, rows), 2)
    )


@task(
    4247,
    "Take the integer half of the total of two multiples of a thousand.",
    cases(*product((1000, 6000, 7000, 19000, 50000), (2000, 11000, 42000))),
)
def share(x):
    return sum(ints(x)) // 2


def polynomials():
    rng = draw(4319)
    for n, m in product((1, 2, 4, 7), (1, 3, 5, 8)):
        a = [rng.randrange(20) for _ in range(n)]
        b = [rng.randrange(100) for _ in range(m)]
        yield lines((n, m), a, b)
    yield lines((2, 2), [998244352, 1], [998244352, 2])
    yield lines((1, 3), [0], [1, 2, 3])


@task(
    4319,
    "Multiply small coefficient arrays by distributing every term and collecting equal degrees.",
    polynomials(),
)
def distribute(x):
    h, s, t = x.splitlines()
    n, m = ints(h)
    if n * m > 100000:
        raise NotImplementedError
    c = [0] * (n + m - 1)
    for i, a in enumerate(ints(s)):
        for j, b in enumerate(ints(t)):
            c[i + j] += a * b
    return [v % 998244353 for v in c]


def heights():
    rng = draw(4412)
    for n in range(1, 14):
        a = [
            rng.choice(
                [
                    1500,
                    1649,
                    1650,
                    1651,
                    1699,
                    1700,
                    1748,
                    1750,
                    1799,
                    1800,
                    1849,
                    1851,
                    1900,
                ]
            )
            for _ in range(n)
        ]
        yield lines(n, *[f"{v // 10}.{v % 10}" for v in a])


@task(
    4412,
    "Assign each height using the five breakpoints applied to exact decimal values. Avoid equality at the ambiguously worded final break.",
    heights(),
)
def frequencies(x):
    n, *values = x.split()
    counts = [0] * 6
    for value in values:
        counts[bisect_right([165, 170, 175, 180, 185], Decimal(value))] += 1
    return lines(*(str(j) + ":" + "*" * v for j, v in enumerate(counts, 1)))


@task(
    4446,
    "Retain all occurrences of the letter at the specified position and hide every other letter.",
    [
        lines(len(s), s, k)
        for s in ("b", "xy", "axis", "bbb", "ababa", "paint", "matter", "abcabcabcd")
        for k in (1, len(s), 1 + len(s) // 2)
    ],
)
def mask(x):
    n, s, k = x.split()
    return "".join(c if c == s[int(k) - 1] else "*" for c in s)
