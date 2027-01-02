"""Independent answer functions for tasks 918–1217."""

from collections import Counter
from itertools import combinations
from math import lcm
from . import arrays, cases, draw, ints, lines, task


def digits():
    rng = draw(918)
    for n in [1, 2, 3, 4, 5, 6, 8, 9, 10, 11, 14, 20, 31]:
        edits = [(1, n, 9)] + [
            (a := rng.randint(1, n), rng.randint(a, n), rng.randint(1, 9))
            for _ in range(5)
        ]
        yield lines((n, len(edits)), *edits)


@task(
    918,
    "Edit every character in the inclusive range and read back the whole decimal expansion after each operation.",
    digits(),
)
def decimal(x):
    header, *rows = x.splitlines()
    n, q = ints(header)
    if n * q > 500000:
        raise NotImplementedError
    assert q == len(rows)
    s = ["1"] * n
    result = []
    for z in rows:
        a, b, d = ints(z)
        for i in range(a - 1, b):
            s[i] = str(d)
        v = 0
        for c in s:
            v = (10 * v + int(c)) % 998244353
        result.append(v)
    return lines(*result)


@task(
    942,
    "Compute the least common multiple with two.",
    cases(
        1,
        2,
        3,
        4,
        5,
        9,
        10,
        11,
        18,
        27,
        73,
        100,
        101,
        404,
        909,
        99999,
        999998,
        1000000000,
    ),
)
def twice(x):
    return lcm(int(x), 2)


@task(
    943,
    "Copy each character and change the case at the one-indexed location only.",
    [
        lines((len(s), k), s)
        for s in ["A", "BC", "ABC", "CBAB", "ABCACAB", "B" * 50]
        for k in {1, len(s), 1 + len(s) // 2}
    ],
)
def lower(x):
    n, k, s = x.split()
    return "".join(v.lower() if i == int(k) else v for i, v in enumerate(s, 1))


def cards():
    rng = draw(957)
    for idx in [
        (0, 4, 8),
        (6, 4, 2),
        (3, 4, 5),
        (0, 3, 6),
        (1, 4, 7),
        (2, 5, 8),
        (0, 1, 2),
        (6, 7, 8),
        (0, 8),
        (4,),
        (5, 6, 0),
        (0, 1, 8, 7),
        (1, 3, 4, 8),
        (0, 3, 7),
    ]:
        a = rng.sample(range(1, 99), 9)
        calls = [100] + [a[i] for i in idx]
        yield lines(a[:3], a[3:6], a[6:], len(calls), *calls)


@task(957, "Test all eight winning lines against the chosen numbers.", cards())
def bingo(x):
    data = ints(x)
    a = [data[i : i + 3] for i in (0, 3, 6)]
    called = set(data[10:])
    paths = (
        a
        + list(zip(*a))
        + [[a[i][i] for i in range(3)], [a[i][2 - i] for i in range(3)]]
    )
    return "Yes" if any(set(q) <= called for q in paths) else "No"


@task(
    995,
    "Sum the product for each unordered pair of positions.",
    arrays(
        [
            (0, 0),
            (1, 1),
            (0, 1, 0),
            (100, 100),
            (0, 2, 2),
            (6, 5, 4),
            (7, 7, 7, 7),
            (8, 0, 1, 9, 10),
            range(10),
            (2,) * 13,
            (99,) * 50,
        ]
    ),
)
def pairs(x):
    n, *a = ints(x)
    return sum(i * j for i, j in combinations(a, 2))


@task(
    1001,
    "Sum the sequence as written for short lengths. For large examples detect the first repeated state and sum whole cycles.",
    cases(
        (1, 0, 12),
        (1, 11, 17),
        (4, 0, 1),
        (5, 1, 2),
        (2, 3, 8),
        (9, 9, 10),
        (6, 3, 17),
        (10, 7, 17),
        (100, 16, 19),
        (53, 9, 29),
        (122, 18, 37),
        (7, 88, 123),
        (10**10, 2, 13),
        (10**10, 3, 8),
    ),
)
def squares(x):
    n, v, m = ints(x)
    history = []
    pos = {}
    while len(history) < n and v not in pos:
        pos[v] = len(history)
        history.append(v)
        v = v * v % m
    if len(history) == n:
        return sum(history)
    c = history[pos[v] :]
    count, j = divmod(n - len(history), len(c))
    return sum(history) + count * sum(c) + sum(c[:j])


@task(
    1055,
    "Count the remaining hours on the thirtieth and all hours on the thirty-first. Complete the domain from 1 to 23.",
    cases(*range(1, 24)),
)
def hours(x):
    return 24 + len(range(int(x), 24))


@task(
    1064,
    "Transfer a milliliter at a time until the first bottle is full or the second is empty.",
    cases(
        *[
            (a, b, c)
            for a, b in ((1, 1), (2, 1), (12, 5), (17, 17), (20, 2))
            for c in (1, 7, 13, 20)
        ]
    ),
)
def pour(x):
    a, b, c = ints(x)
    while b < a and c > 0:
        b += 1
        c -= 1
    return c


@task(
    1098,
    "Check the multiset of nonzero letter counts.",
    cases(
        "ABCD",
        "AAAA",
        "BBCC",
        "AAAC",
        "BDBD",
        "JSJJ",
        "RZZR",
        "CCMM",
        "CCMN",
        "VVWW",
        "ZZXZ",
        "XUXU",
        "AXXA",
        "GHII",
        "DDDD",
        "ZYYZ",
    ),
)
def two(x):
    return "Yes" if sorted(Counter(x.strip()).values()) == [2, 2] else "No"


def grids():
    rng = draw(1189)
    for count in range(13):
        a = sorted(rng.sample(range(-21, 22), 2 + count % 6))
        b = sorted(rng.sample(range(-41, 33), 2 + count % 5))
        yield lines((len(a), len(b)), a, b)
    yield lines((2, 3), (-(10**9), 10**9), (-(10**9), 0, 10**9))


@task(
    1189,
    "Enumerate both pairs of parallel lines and multiply their distances before reducing the sum.",
    grids(),
)
def rectangles(x):
    head, row, col = x.splitlines()
    a, b = ints(row), ints(col)
    if len(a) * len(b) > 900:
        raise NotImplementedError
    return sum(
        (v - u) * (d - c) for u, v in combinations(a, 2) for c, d in combinations(b, 2)
    ) % (10**9 + 7)


@task(
    1199,
    "Read off each ball's position in the repeated pattern. For long public inputs use the equivalent full-period count.",
    cases(
        *[
            (n, a, b)
            for a, b in ((0, 1), (5, 0), (1, 1), (2, 5), (3, 2), (8, 11))
            for n in (1, 5, 9, 17)
        ]
    ),
)
def blue(x):
    n, a, b = ints(x)
    if n <= 1000:
        return sum(i % (a + b) < a for i in range(n))
    return n // (a + b) * a + min(n % (a + b), a)


def haiku():
    rng = draw(1217)
    for j in range(14):
        alphabet = "az" if j % 3 == 0 else "zyxwvutmnpqbcdea"
        yield lines(
            ",".join("".join(rng.choice(alphabet) for _ in range(n)) for n in (5, 7, 5))
        )


@task(
    1217,
    "Replace the two separators at positions six and fourteen while preserving all letters.",
    haiku(),
)
def split(x):
    s = x.strip()
    assert len(s) == 19 and s[5] == s[13] == ","
    return (s[:5], s[6:13], s[14:])
