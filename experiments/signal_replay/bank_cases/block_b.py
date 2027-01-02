"""Small independent cases for tasks 330–620."""

from itertools import combinations, permutations
from functools import lru_cache
from math import isqrt, lcm, prod
from . import arrays, cases, task, lines, ints, draw


def polynomials():
    ds = [
        (2, [2]),
        (3, [1]),
        (7, [3, 1]),
        (5, [1, 0, 1]),
        (11, [-1, 0, 1]),
        (2, [0, -1, 1]),
        (3, [0, 0, 0, 3]),
        (5, [0, 2, 1, 2]),
        (13, [11, 1]),
        (17, [0, 0, -2]),
    ]
    for i, (p, c) in enumerate(ds):
        q, d = ds[i - 1]
        yield lines((len(c) - 1, p), c, (len(d) - 1, q), d, (0, 0))


@task(
    330,
    "Try every possible input for tiny polynomials. Include two data sets and the terminator in each new case.",
    polynomials(),
)
def roots(x):
    seq = iter(x.splitlines())
    ans = []
    for row in seq:
        n, p = ints(row)
        if not p:
            break
        assert p <= 100
        c = ints(next(seq))
        assert n + 1 == len(c) and c[-1] != 0
        ans.append(
            sum(sum(a * z**i for i, a in enumerate(c)) % p == 0 for z in range(p))
        )
    return lines(*ans)


@task(
    376,
    "Enumerate bounded digit choices by position, tracking whether the prefix is tight.",
    cases(
        1,
        4,
        9,
        10,
        12,
        18,
        19,
        20,
        99,
        100,
        107,
        199,
        200,
        201,
        578,
        999,
        1000,
        1010,
        10008,
        10**16,
    ),
)
def digit_sum(x):
    s = x.strip()

    @lru_cache(None)
    def opt(i, tight):
        if i == len(s):
            return 0
        end = int(s[i]) if tight else 9
        return max(v + opt(i + 1, tight and v == end) for v in range(end + 1))

    return opt(0, True)


@task(
    386,
    "Use a table for all two factors in the range one to nine.",
    cases(*[(a, b) for a in (1, 8, 9, 10, 20) for b in (1, 9, 10, 13)]),
)
def products(x):
    return {(a, b): a * b for a in range(1, 10) for b in range(1, 10)}.get(
        tuple(ints(x)), -1
    )


@task(
    390,
    "Build the integer sequence from its first two elements.",
    cases(1, 2, 3, 4, 6, 7, 9, 10, 12, 17, 23, 36, 48, 79, 81, 82, 83, 84, 85, 86),
)
def lucas(x):
    a = [2, 1]
    for _ in range(85):
        a.append(a[-1] + a[-2])
    return a[int(x)]


def rooms():
    rng = draw(440)
    for t in range(1, 15):
        visits = [sorted(rng.sample(range(t + 1), 2)) for _ in range(t % 5 + 2)]
        yield lines((len(visits), t), *visits)
    yield lines((4, 4), (0, 1), (1, 2), (2, 3), (3, 4))


@task(
    440,
    "Count every interval covering the current unit of time. Departures precede simultaneous arrivals.",
    rooms(),
)
def occupied(x):
    header, *rows = x.splitlines()
    n, t = ints(header)
    if n * t > 200000:
        raise NotImplementedError
    intervals = [ints(r) for r in rows]
    return max(sum(left <= i < right for left, right in intervals) for i in range(t))


def jobs():
    rng = draw(444)
    for specs in [[(2, 1)], [(3, 3)], [(2, 4), (1, 4), (1, 4)], [(3, 4), (1, 2)]]:
        yield lines(len(specs), *specs)
    for n in range(2, 7):
        for bonus in (1, 6):
            yield lines(
                n,
                *[
                    (rng.randint(1, 6), rng.randint(bonus, 4 * n + bonus))
                    for _ in range(n)
                ],
            )


@task(
    444,
    "Test all orders for at most eight jobs, and check a longer example in earliest-deadline order.",
    jobs(),
)
def feasible(x):
    n, *rows = x.splitlines()
    jobs = list(map(ints, rows))
    orders = (
        permutations(jobs) if int(n) <= 8 else [sorted(jobs, key=lambda pair: pair[1])]
    )
    for order in orders:
        time = 0
        for t, d in order:
            time += t
            if time > d:
                break
        else:
            return "Yes"
    return "No"


def trees():
    rng = draw(450)
    for n in range(3, 16):
        edges = [(i, rng.randrange(1, i), rng.randint(1, 35)) for i in range(2, n + 1)]
        k = rng.randint(1, n)
        q = [rng.sample([j for j in range(1, n + 1) if j != k], 2) for _ in range(4)]
        yield lines(n, *edges, (len(q), k), *q)


@task(
    450,
    "Traverse from the required intermediate vertex to compute the length of each leg.",
    trees(),
)
def routes(x):
    n, *rows = x.splitlines()
    n = int(n)
    graph = [[] for _ in range(n + 1)]
    for e in rows[: n - 1]:
        i, j, c = ints(e)
        graph[i].append((j, c))
        graph[j].append((i, c))
    q, k = ints(rows[n - 1])
    distance = {k: 0}
    stack = [k]
    while stack:
        u = stack.pop()
        for v, d in graph[u]:
            if v not in distance:
                distance[v] = distance[u] + d
                stack.append(v)
    assert len(distance) == n and len(rows[n:]) == q
    return lines(*(sum(distance[j] for j in ints(r)) for r in rows[n:]))


@task(
    589,
    "Simulate the alternating turns in order, dropping the odd cookie before each handoff.",
    cases(
        *[
            (a, b, k)
            for a, b in [(1, 1), (1, 2), (3, 10), (50, 20)]
            for k in (1, 2, 3, 10, 99)
        ]
    ),
)
def cookies(x):
    a, b, n = ints(x)
    v = [a, b]
    for t in range(n):
        j = t % 2
        v[j] //= 2
        v[1 - j] += v[j]
    return v


def graphs():
    for n in range(3, 11):
        base = [(i, i + 1) for i in range(1, n)]
        for edges in (base, base + [(1, 3)]):
            yield lines((n, len(edges), 1, n), *edges)


@task(
    593,
    "Propagate the vertices reachable at each exact length through twice the maximum shortest odd walk length.",
    graphs(),
)
def prime_walk(x):
    header, *edges = x.splitlines()
    n, m, s, t = ints(header)
    if n > 100:
        raise NotImplementedError
    adj = [set() for _ in range(n + 1)]
    for e in edges:
        u, v = ints(e)
        adj[u].add(v)
        adj[v].add(u)
    reached = {s}
    for length in range(1, 4 * n + 10):
        reached = set().union(*(adj[j] for j in reached))
        if (
            t in reached
            and length >= 2
            and all(length % i for i in range(2, isqrt(length) + 1))
        ):
            return length
    # With revisits allowed, an odd walk can be extended by two. The shortest
    # odd walk has fewer than 2*n edges by parity expansion.
    return -1


@task(
    609,
    "Enumerate nonoverlapping pairs of substrings and compare strings directly.",
    [
        lines(len(s), s)
        for s in (
            "ab",
            "aa",
            "aaa",
            "aaaa",
            "aaabaaa",
            "abcba",
            "ababa",
            "abcd",
            "abcabc",
            "abcabcd",
            "babababa",
            "axbxax",
            "xyxyxxyz",
            "aaaaaaab",
        )
    ],
)
def repeated(x):
    length, s = x.split()
    n = int(length)
    if n > 100:
        raise NotImplementedError
    return max(
        [0]
        + [
            q
            for q in range(1, n // 2 + 1)
            for i in range(n - q + 1)
            for j in range(i + q, n - q + 1)
            if s[i : i + q] == s[j : j + q]
        ]
    )


@task(
    615,
    "Try each choice of four sticks. In sorted order, the first and last pairs must each match.",
    arrays(
        [
            (1, 2, 3, 4),
            (6, 6, 6, 6),
            (2, 1, 2, 1),
            (8, 3, 3, 3),
            (3, 3, 3, 2, 2),
            (7, 3, 8, 7, 8),
            (2, 3, 3, 2, 8, 8),
            (5, 8, 5, 5, 5, 1, 1),
            (1, 1, 2, 4, 9),
            (1, 1, 1, 2, 3, 4, 4, 4),
            (3, 5, 3, 5, 6, 6, 6, 6),
            (10**9,) * 4,
        ]
    ),
)
def area(x):
    n, *a = ints(x)
    if n > 30:
        raise NotImplementedError
    return max(
        [0] + [u * v for u, s, t, v in combinations(sorted(a), 4) if u == s and t == v]
    )


@task(
    620,
    "Compute the integer least common multiple. Verify all inputs and the limit on their product.",
    arrays(
        [
            (1, 1),
            (1, 17),
            (2, 2),
            (6, 12),
            (3, 5),
            (5, 7, 11),
            (1, 4, 2, 1),
            (2, 4, 8, 16),
            (9, 6, 15, 1),
            (5, 10, 25, 15),
            (2, 3, 4, 5, 6, 7),
            (97, 101, 103, 107),
            (25, 28, 6, 21),
            (997, 999, 1000),
            (1,) * 10,
        ]
    ),
)
def multiples(x):
    n, *a = ints(x)
    assert len(a) == n and prod(a) <= 2**31 - 1
    return lcm(*a)
