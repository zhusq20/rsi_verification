"""Original panel. Independent calculations for strings, counts and simulations."""

from collections import Counter
import math
from . import task, rng, batches, singles, lines, ints


@task(
    55,
    "Compare every cyclic rotation of the first string with the second.",
    [
        lines(a, b)
        for a, b in [
            ("aa", "aa"),
            ("ab", "ba"),
            ("ab", "cd"),
            ("abcdef", "defabc"),
            ("abc", "acb"),
            ("aabb", "abba"),
            ("aabb", "abab"),
            ("abcdef", "fedcba"),
            ("aaba", "baaa"),
            ("abac", "caab"),
        ]
    ],
)
def rotate(x):
    a, b = x.split()
    return "Yes" if any(a[i:] + a[:i] == b for i in range(len(a))) else "No"


def railway_samples():
    r = rng(56)
    for n, m in [
        (1, 1),
        (3, 1),
        (2, 2),
        (3, 4),
        (4, 5),
        (2, 7),
        (7, 3),
        (8, 12),
        (10, 6),
        (12, 13),
    ]:
        intervals = [sorted((r.randint(1, m), r.randint(1, m))) for _ in range(n)]
        yield lines((n, m), *intervals)


@task(
    56,
    "For each possible spacing, explicitly test the station numbers inside each souvenir range.",
    railway_samples(),
)
def souvenirs(x):
    h, *rows = x.splitlines()
    n, m = ints(h)
    intervals = list(map(ints, rows))
    return lines(
        *(
            sum(any(t % d == 0 for t in range(a, b + 1)) for a, b in intervals)
            for d in range(1, m + 1)
        )
    )


@task(
    57,
    "Compute both areas, including equal areas and extremal lengths.",
    singles(
        (1, 1, 1, 1),
        (1, 3, 4, 1),
        (1, 7, 2, 2),
        (2, 2, 3, 3),
        (3, 4, 6, 2),
        (20, 30, 15, 40),
        (10000, 10000, 10000, 9999),
        (8, 5, 7, 6),
        (9, 11, 8, 12),
        (2, 1, 1, 9),
    ),
)
def area(x):
    a, b, c, d = ints(x)
    return max(a * b, c * d)


@task(
    66,
    "Count coprime integers by explicit gcd evaluation at every number in each interval.",
    batches(
        [
            (1, 1),
            (2, 2),
            (3, 3),
            (1, 10),
            (4, 18),
            (12, 12),
            (15, 17),
            (21, 97),
            (64, 80),
            (95, 150),
            (200, 225),
        ]
    ),
)
def totient(x):
    t, *rows = x.splitlines()
    out = []
    for s in rows:
        a, b = ints(s)
        assert 1 <= a <= b <= 300
        out.append(
            sum(
                i % sum(math.gcd(i, j) == 1 for j in range(1, i + 1)) == 0
                for i in range(a, b + 1)
            )
        )
    return lines(*out)


@task(
    72,
    "Enumerate every candidate difficulty threshold between the two extremes.",
    [
        lines(len(a), a)
        for a in [
            (1, 1),
            (2, 3),
            (1, 50),
            (1, 2, 2, 3),
            (3, 1, 5, 5),
            (8, 3, 1, 4),
            (3, 3, 4, 4, 2, 2),
            (1, 8, 7, 5, 6, 9),
            (10, 3),
            (9, 9, 9, 9),
        ]
    ],
)
def thresholds(x):
    n, *d = ints(x)
    return sum(sum(a < k for a in d) == n // 2 for k in range(min(d), max(d) + 1))


def apples_data():
    r = rng(75)
    for n in [1, 2, 3, 4, 2, 3, 4, 6, 7, 9]:
        sizes = [r.randint(2, 10) for _ in range(n)]
        ops = [(1, i + 1, v) for i, v in enumerate(sizes)]
        ops += [(2, r.randint(1, n), r.randint(1, 5)) for _ in range(n)]
        yield lines(n, sizes, len(ops), *ops)
    yield lines(2, (2, 3), 2, (1, 2, 3), (1, 2, 1))
    yield lines(3, (1, 2, 3), 1, (2, 3, 1))


@task(
    75,
    "Simulate each box in sequence up to the first invalid harvest or shipment.",
    apples_data(),
)
def apples(x):
    n, size, t, *rows = x.splitlines()
    v = [0] * int(n)
    size = ints(size)
    for s in rows:
        op, j, a = ints(s)
        v[j - 1] += a if op == 1 else -a
        if not 0 <= v[j - 1] <= size[j - 1]:
            return j
    return 0


@task(
    82,
    "Apply the Gregorian leap-year rule inclusively, including centuries.",
    [
        lines(t, (0, 0))
        for t in [
            (1, 2),
            (4, 4),
            (3, 7),
            (99, 100),
            (100, 101),
            (400, 401),
            (1896, 1904),
            (1999, 2001),
            (2020, 2024),
            (2100, 2100),
            (2901, 2920),
        ]
    ]
    + [lines((1600, 1600), (1700, 1700), (1800, 1800), (2000, 2000), (0, 0))],
)
def leap(x):
    from calendar import isleap

    out = []
    for s in x.splitlines()[:-1]:
        a, b = ints(s)
        out.append("\n".join(str(i) for i in range(a, b + 1) if isleap(i)) or "NA")
    return "\n\n".join(out)


@task(
    93,
    "Enumerate two coordinates and check the implied third.",
    singles(
        (2, 0),
        (2, 1),
        (2, 3),
        (2, 4),
        (2, 5),
        (2, 6),
        (3, 3),
        (5, 8),
        (10, 15),
        (8, 2),
        (7, 20),
        (15, 17),
    ),
)
def triples(x):
    k, s = ints(x)
    return sum(0 <= s - a - b <= k for a in range(k + 1) for b in range(k + 1))


@task(
    95,
    "After shuffling at most one letter may have odd multiplicity.",
    batches(
        [
            "a",
            "z",
            "za",
            "aa",
            "abca",
            "bbcca",
            "ababcd",
            "abcde",
            "hello",
            "abcdefghijklmnopqrstuvwxyz",
        ]
    ),
)
def shuffle(x):
    t, *s = x.split()
    return lines(*(max(0, sum(v % 2 for v in Counter(t).values()) - 1) for t in s))


@task(
    101,
    "Count strings containing the source as a subsequence by the number of failures before the last greedy match. Includes 1 and a, a known counterexample.",
    [
        lines(k, s)
        for k, s in [
            (1, "a"),
            (1, "z"),
            (1, "aa"),
            (2, "a"),
            (2, "abc"),
            (3, "aaa"),
            (4, "zzzz"),
            (5, "b"),
            (6, "oof"),
            (5, "abca"),
            (9, "computer"),
            (10, "test"),
        ]
    ],
)
def inserted(x):
    v, s = x.split()
    k, n = int(v), len(s)
    mod = 10**9 + 7
    return (
        sum(
            math.comb(n + i - 1, i) * pow(25, i, mod) * pow(26, k - i, mod)
            for i in range(k + 1)
        )
        % mod
    )


def swap_cases():
    r = rng(102)
    cases = []
    for n in [1, 2, 3, 4, 4, 5, 6, 7, 8, 12]:
        a = list(range(1, n + 1))
        cases.append((n, r.sample(a, n), r.sample(a, n)))
    for s in cases:
        yield lines(1, *s)
    yield lines(len(cases), *(item for case in cases for item in case))


@task(102, "Count inversions of the initial order in target coordinates.", swap_cases())
def swaps(x):
    from itertools import combinations

    it = iter(ints(x))
    out = []
    for i in range(next(it)):
        n = next(it)
        a = [next(it) for j in range(n)]
        p = {next(it): j for j in range(n)}
        out.append(sum(p[u] > p[v] for u, v in combinations(a, 2)))
    return lines(*out)


@task(
    103,
    "Append one digit per completed century.",
    singles(100, 200, 400, 500, 900, 1000, 1500, 2000, 3300, 9900, 10000),
)
def successor(x):
    return "ai1333" + "3" * (int(x) // 100)
