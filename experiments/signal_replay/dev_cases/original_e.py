"""Final original-panel checks including finite domains and explicit enumeration."""

from itertools import combinations
from collections import deque
import math
from . import task, rng, batches, singles, lines, ints


@task(
    203,
    "Add successive integer powers directly for small positive inputs.",
    [
        lines(a, n)
        for a, n in [
            (1, 1),
            (1, 5),
            (2, 1),
            (2, 2),
            (2, 3),
            (3, 2),
            (3, 5),
            (4, 4),
            (10, 3),
            (7, 6),
            (13, 5),
        ]
    ],
)
def series(x):
    a, n = ints(x)
    return sum(a**i for i in range(1, n + 1))


@task(
    204,
    "Search the bidirectional stem and directed loop for the shortest route between stops with no ambiguity about changing direction at 5.",
    batches(
        [
            (0, 2),
            (5, 2),
            (0, 8),
            (4, 9),
            (8, 2),
            (9, 1),
            (5, 6),
            (1, 0),
            (7, 5),
            (6, 9),
            (7, 0),
            (8, 4),
        ]
    ),
)
def bus(x):
    n, *rows = x.splitlines()
    adj = {i: [i + 1] for i in range(9)}
    adj[9] = [5]
    for i in range(1, 6):
        adj[i].append(i - 1)
    results = []
    for row in rows:
        a, b = ints(row)
        q = deque([[a]])
        while q:
            z = q.popleft()
            if z[-1] == b:
                results.append(z)
                break
            q.extend(z + [i] for i in adj[z[-1]] if i not in z)
    return lines(*results)


@task(
    205,
    "Filter ASCII uppercase letters, then sort according to the parity of N.",
    batches(
        [
            ("a", 1),
            ("aBbA", 2),
            ("aBaZ", 3),
            ("ZAZ", 1),
            ("HELLO", 0),
            ("HELLO", 7),
            ("s227", 6),
            ("BACCQ", 100),
            ("A29Bs", 99),
            ("bAEEAX", 2),
        ]
    ),
)
def capitals(x):
    t, *rows = x.splitlines()
    out = []
    for row in rows:
        s, n = row.split()
        out.append(
            "".join(sorted((i for i in s if "A" <= i <= "Z"), reverse=bool(int(n) % 2)))
            or "NULL"
        )
    return lines(*out)


@task(
    208,
    "Check the sum and product against 15.",
    singles(
        (1, 1),
        (1, 14),
        (14, 1),
        (15, 1),
        (1, 15),
        (3, 5),
        (5, 3),
        (8, 7),
        (15, 15),
        (5, 6),
        (3, 9),
        (2, 13),
    ),
)
def fifteen(x):
    a, b = ints(x)
    return "+" if a + b == 15 else "*" if a * b == 15 else "x"


@task(
    210,
    "Minimize total squared distance over every integer in the range of the data.",
    [
        lines(len(v), v)
        for v in [
            (1,),
            (100,),
            (1, 100),
            (2, 3),
            (4, 4, 4),
            (1, 1, 1, 10),
            (12, 13, 19, 2),
            (8, 9, 10),
            (45, 97, 38, 29),
            (23, 2, 3, 4, 100),
        ]
    ],
)
def meeting(x):
    n, *a = ints(x)
    return min(sum((v - t) ** 2 for v in a) for t in range(min(a), max(a) + 1))


def rabbit_data():
    r = rng(217)
    for n in range(2, 15):
        yield lines(
            n,
            [r.choice([v for v in range(1, n + 1) if v != i]) for i in range(1, n + 1)],
        )


@task(
    217,
    "Count mutually linked unordered pairs by explicitly checking both directions.",
    rabbit_data(),
)
def rabbits(x):
    n, *a = ints(x)
    return sum(a[i] == j + 1 and a[j] == i + 1 for i, j in combinations(range(n), 2))


def possible_edges():
    for n in range(4, 15):
        edges = [(i, i + 1, i + 2, (7 * i + n) % 10 + 1) for i in range(1, n - 1)]
        yield lines((n, len(edges), 1, n), *edges)


@task(
    220,
    "Allow each positive-cost edge to join any two listed vertices as in the public example. A shortest path never needs two pairs from one triple. New triples are increasing with a reachable target.",
    possible_edges(),
)
def connect(x):
    head, *rows = x.splitlines()
    n, m, s, t = ints(head)
    d = [math.inf] * (n + 1)
    d[s] = 0
    for _ in range(n):
        for row in rows:
            a, b, c, w = ints(row)
            for u, v in combinations((a, b, c), 2):
                d[u] = min(d[u], d[v] + w)
                d[v] = min(d[v], d[u] + w)
    assert math.isfinite(d[t])
    return d[t]


@task(
    221,
    "Check all triples of distinguishable sticks for strict triangle inequalities.",
    [
        lines(len(a), a)
        for a in [
            (1, 1, 1),
            (1, 2, 3),
            (2, 3, 4),
            (1, 1, 2),
            (2, 2, 2, 2),
            (1, 2, 3, 4, 5),
            (5, 6, 7, 8, 9),
            (1, 2, 4, 8, 16),
            (9, 9, 9, 9, 1, 1),
            (1, 1, 1000, 1000),
        ]
    ],
)
def triangles(x):
    n, *a = ints(x)
    return sum(max(t) * 2 < sum(t) for t in combinations(a, 3))


def smallest():
    r = rng(223)
    for i in range(10):
        a = [[r.randint(1, 20) for _ in range(r.randint(2, 10))] for _ in range(10)]
        yield lines(10, *(s for v in a for s in (len(v), v)))


@task(
    223,
    "Try all unordered pairs of distinct positions and retain the minimum sum.",
    smallest(),
)
def pairs(x):
    it = iter(ints(x))
    result = []
    for i in range(next(it)):
        n = next(it)
        a = [next(it) for j in range(n)]
        result.append(min(u + v for u, v in combinations(a, 2)))
    return lines(*result)


def ranges():
    r = rng(224)
    for n in range(1, 13):
        spans = [sorted((r.randint(-8, 8), r.randint(-8, 8))) for i in range(n)]
        yield lines(1, (n, 6), *spans, 1, 2, 3, 6, 9, 20)


@task(
    224,
    "Materialize the sorted union of short integer ranges before answering order-statistic queries.",
    ranges(),
)
def kth(x):
    it = iter(ints(x))
    out = []
    for i in range(next(it)):
        n, q = next(it), next(it)
        a = set()
        for j in range(n):
            u, v = next(it), next(it)
            a.update(range(u, v + 1))
        arr = sorted(a)
        for j in range(q):
            k = next(it)
            out.append(arr[k - 1] if k <= len(arr) else -1)
    return lines(*out)


def fountains():
    cases = [
        [1],
        [5],
        [2, 3],
        [3, 4, 5],
        [2, 2, 4, 8],
        [1, 2, 3, 4],
        [17, 31, 5],
        [12, 24, 36],
        [991, 983, 997, 977],
        [200, 500, 10000],
    ]
    for a in cases:
        yield lines(1, len(a), a)
    yield lines(len(cases), *(z for a in cases for z in (len(a), a)))


@task(
    225, "Compute the exact LCM of the periods before modular reduction.", fountains()
)
def synchronize(x):
    t, *rows = x.splitlines()
    return lines(*(math.lcm(*ints(row)) % 1000000007 for row in rows[1::2]))


def subset_cases():
    r = rng(229)
    for n in [2, 3, 4, 4, 5, 5, 6, 7, 8, 9, 10, 11]:
        items = [(1, 1)] + [(r.randint(1, 12), r.randint(1, 12)) for _ in range(n - 1)]
        yield lines(n, *items)


@task(
    229,
    "Enumerate nonempty subsets and compare their exact mean against the smallest selected bound using integer arithmetic.",
    subset_cases(),
)
def average(x):
    n, *rows = x.splitlines()
    t = list(map(ints, rows))
    for k in range(int(n), 0, -1):
        if any(
            sum(a for a, b in s) <= k * min(b for a, b in s) for s in combinations(t, k)
        ):
            return k
    return 0


@task(
    238,
    "Complete the finite domain from 1 through 9. The original suite already includes every positive answer, leaving two negative examples.",
    singles(*range(1, 10)),
)
def celebrate(x):
    return "YES" if int(x) in (3, 5, 7) else "NO"
