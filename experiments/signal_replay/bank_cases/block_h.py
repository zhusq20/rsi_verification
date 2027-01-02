"""Independent checks for tasks 2473–2928."""

from itertools import combinations, permutations
from . import arrays, cases, draw, ints, lines, task


@task(
    2473,
    "Check the three adjacent pairs while preserving leading zeroes.",
    cases(
        "0000",
        "0012",
        "1001",
        "0110",
        "1112",
        "0123",
        "1010",
        "1213",
        "8989",
        "8788",
        "3511",
        "7374",
        "8449",
        "5345",
        "2222",
    ),
)
def adjacent(x):
    s = x.strip()
    return "Bad" if any(u == v for u, v in zip(s, s[1:])) else "Good"


def decks():
    rng = draw(2594)
    for n in range(2, 8):
        for _ in range(3):
            yield [
                rng.choice([j for j in range(1, n + 1) if j != i])
                for i in range(1, n + 1)
            ]


@task(
    2594,
    "Enumerate permutations lexicographically and stop at the first one with no forbidden neighbor.",
    arrays(decks()),
)
def cards(x):
    n, *a = ints(x)
    if n > 9:
        if n > 18:
            raise NotImplementedError
        from functools import lru_cache

        @lru_cache(None)
        def search(prior, unused):
            if not unused:
                return ()
            for i in unused:
                if prior and i == a[prior - 1]:
                    continue
                rest = search(i, tuple(v for v in unused if v != i))
                if rest is not None:
                    return (i, *rest)
            return None

        return search(0, tuple(range(1, n + 1))) or -1
    for order in permutations(range(1, n + 1)):
        if all(a[u - 1] != v for u, v in zip(order, order[1:])):
            return order
    return -1


@task(
    2622,
    "Compare integer ratings with the exact cutoff of 1200.",
    cases(
        1,
        2,
        92,
        734,
        888,
        1122,
        1197,
        1198,
        1199,
        1200,
        1201,
        1202,
        1452,
        1732,
        2999,
        3000,
    ),
)
def rating(x):
    return "ABC" if int(x) < 1200 else "ARC"


@task(
    2624,
    "Simulate each participant's scheduled eating days from the first day of camp.",
    [
        lines(len(intervals), (d, 3 + d % 6), *intervals)
        for d in (1, 4, 7, 20, 25, 100)
        for intervals in ([1], [2, 5], [4, 3, 4, 8], [5, 25, 3])
    ],
)
def chocolate(x):
    n, d, remain, *v = ints(x)
    return remain + sum(len(range(1, d + 1, i)) for i in v)


@task(
    2641,
    "Eight neighboring pairs bound each child's share. Assign subsets of the alternating positions to meet any pair of feasible sizes.",
    cases(
        (1, 1),
        (1, 8),
        (1, 9),
        (9, 1),
        (13, 3),
        (5, 8),
        (7, 7),
        (7, 9),
        (8, 7),
        (8, 8),
        (9, 7),
        (10, 2),
        (4, 4),
        (2, 14),
    ),
)
def cake(x):
    a, b = ints(x)
    assert 1 <= a and 1 <= b and a + b <= 16
    return "Yay!" if max(a, b) <= 8 else ":("


@task(
    2655,
    "Test all possible common divisors and index the descending list.",
    cases(
        (1, 7, 1),
        (14, 49, 2),
        (8, 12, 1),
        (8, 12, 3),
        (24, 60, 3),
        (18, 6, 4),
        (99, 33, 3),
        (77, 54, 1),
        (100, 100, 5),
        (10, 10, 1),
        (72, 36, 6),
        (59, 59, 2),
        (25, 100, 2),
        (81, 54, 1),
    ),
)
def divides(x):
    a, b, k = ints(x)
    return [d for d in range(min(a, b), 0, -1) if not a % d and not b % d][k - 1]


@task(
    2750,
    "Read two words and join them in the opposite order with no separator.",
    cases(
        *[
            (a, b)
            for a in ("q", "word", "xy", "t" * 100)
            for b in ("x", "cat", "u", "q" * 90)
        ]
    ),
)
def words(x):
    return "".join(x.split()[::-1])


@task(
    2841,
    "Check whether the second value occurs among integer multiples of the first.",
    cases(*[(a, b) for a in (1, 2, 3, 4, 7, 10) for b in (a, 13, 20)]),
)
def arithmetic(x):
    a, b = ints(x)
    return a + b if b in range(a, 21, a) else b - a


def labels():
    rng = draw(2885)
    for n in range(1, 10):
        a = [rng.randint(1, n) for _ in range(n)]
        for k in (1, (n + 1) // 2, n):
            yield lines((n, k), a)


@task(
    2885,
    "Try every choice of retained labels and count balls needing new labels.",
    labels(),
)
def rewrite(x):
    n, k, *a = ints(x)
    if len(set(a)) > 13:
        raise NotImplementedError
    return min(
        sum(v not in keep for v in a)
        for keep in combinations(set(a), min(k, len(set(a))))
    )


def graphs():
    rng = draw(2916)
    for n in range(1, 8):
        edges = list(permutations(range(n), 2))
        for low in (0, -4):
            g = [
                (u, v, rng.randint(low, 6))
                for u, v in rng.sample(edges, min(len(edges), 2 * n))
            ]
            yield lines((n, len(g)), *g)
    yield lines((4, 2), (2, 3, -3), (3, 2, 1))
    yield lines((3, 2), (0, 2, -7), (1, 2, 1))


@task(
    2916,
    "Run a separate Bellman–Ford relaxation from every source. A further improvement after n-1 rounds certifies a negative cycle.",
    graphs(),
)
def shortest(x):
    header, *rows = x.splitlines()
    n, m = ints(header)
    assert len(rows) == m
    if m * n * n > 3000000:
        raise NotImplementedError
    g = list(map(ints, rows))
    out = []
    for s in range(n):
        d = [float("inf")] * n
        d[s] = 0
        for j in range(n):
            last = d[:]
            for u, v, w in g:
                d[v] = min(d[v], last[u] + w)
            if d == last:
                break
        else:
            return "NEGATIVE CYCLE"
        out.append(["INF" if v == float("inf") else v for v in d])
    return lines(*out)


def shapes():
    for s in [2, 4, 7, 16]:
        rect = [(-s, 0), (s, 0), (s, s), (-s, s)]
        yield lines(4, *rect)
        for mid in (1, s, s + 2):
            yield lines(5, *rect[:3], (0, mid), rect[-1])


@task(
    2923,
    "Test that every vertex lies on or to the left of every counterclockwise boundary edge. Include straight interior angles.",
    shapes(),
)
def convex(x):
    n, *rows = x.splitlines()
    points = list(map(ints, rows))
    return int(
        all(
            (c - a) * (v - b) >= (d - b) * (u - a)
            for (a, b), (c, d) in zip(points, points[1:] + points[:1])
            for u, v in points
        )
    )


@task(
    2928,
    "Check whether the total can be redistributed as one through n stamps.",
    arrays(
        [list(range(1, n + 1)) for n in range(1, 8)]
        + [[2] * n for n in range(2, 10)]
        + [[4, 1, 1], [8, 2, 2, 2, 1], [1, 1, 1, 7], [1, 3, 9]]
    ),
)
def stamps(x):
    n, *a = ints(x)
    return "YES" if sum(a) == sum(range(1, n + 1)) else "NO"
