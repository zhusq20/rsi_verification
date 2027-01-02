"""Cross-checks for tasks 1701–2005."""

from collections import Counter
from functools import lru_cache
from itertools import combinations, product
from . import cases, draw, ints, lines, task


@task(
    1701,
    "Check the legal alphabet separately on odd and even positions.",
    cases(
        "R",
        "L",
        "U",
        "D",
        "RL",
        "LR",
        "RU",
        "DU",
        "LD",
        "UR",
        "DDU",
        "UDLR",
        "RLRLRL",
        "UUUDDD",
        "RLRR",
        "DDRLL",
        "ULUR",
        "RULU",
        "U" * 100,
    ),
)
def dance(x):
    return (
        "Yes"
        if all(step in ("RUD", "LUD")[i % 2] for i, step in enumerate(x.strip()))
        else "No"
    )


@task(
    1707,
    "Use inclusive endpoints. Count the short ranges directly and cross-check with the difference of floors.",
    cases(
        (0, 0, 1),
        (0, 1, 7),
        (0, 13, 1),
        (0, 12, 5),
        (1, 1, 2),
        (1, 2, 2),
        (1, 5, 9),
        (7, 9, 3),
        (10, 19, 5),
        (11, 11, 11),
        (88, 103, 11),
        (22, 45, 2),
        (10**18 - 71, 10**18, 10**18),
    ),
)
def count(x):
    a, b, d = ints(x)
    n = b // d - (a - 1) // d
    if b - a < 1000:
        assert n == sum(i % d == 0 for i in range(a, b + 1))
    return n


def regions():
    rng = draw(1738)
    for n in range(1, 14):
        points = rng.sample(list(product(range(-5, 6), repeat=2)), n)
        a, b = points[0]
        boxes = [
            (-7, -7, 7, 7),
            (a, b, a, b),
            (a, b, 5, 5),
            (-6, -6, a, b),
            (-1, -1, 1, 1),
            (0, 0, 0, 3),
        ]
        yield lines((n, len(boxes)), *points, *boxes)


@task(
    1738,
    "Check each point against every closed rectangle including boundary points and zero widths.",
    regions(),
)
def regions_sum(x):
    head, *rows = x.splitlines()
    n, m = ints(head)
    if n * m > 100000:
        raise NotImplementedError
    points = [ints(z) for z in rows[:n]]
    return lines(
        *(
            sum(x0 <= i <= x1 and y0 <= j <= y1 for i, j in points)
            for x0, y0, x1, y1 in map(ints, rows[n:])
        )
    )


@task(
    1744,
    "Search all short legal eating sequences, tracking which cookie types are left and whether the previous poison has been cured.",
    cases(*[(a, b, c) for a in (0, 1, 3) for b in (0, 2) for c in (0, 1, 3, 6)]),
)
def snacks(x):
    a, b, c = ints(x)

    @lru_cache(None)
    def optimize(i, j, k, sick):
        ans = 0
        if i:
            ans = max(ans, optimize(i - 1, j, k, False))
        if j:
            ans = max(ans, 1 + optimize(i, j - 1, k, False))
        if k and not sick:
            ans = max(ans, 1 + optimize(i, j, k - 1, True))
        return ans

    if max(a, b, c) > 20:
        return b + min(c, a + b + 1)
    return optimize(a, b, c, False)


@task(
    1772,
    "Count positions at which the entire window differs from the second string in exactly one letter. Include overlaps.",
    [
        lines(a, b)
        for a, b in [
            ("a", "b"),
            ("a", "a"),
            ("bb", "a"),
            ("ab", "a"),
            ("abc", "ac"),
            ("aba", "aa"),
            ("abc", "aaa"),
            ("ccab", "cab"),
            ("abababab", "aba"),
            ("xyzxyzzz", "wxy"),
            ("abcbabc", "acc"),
            ("aaaaaaaa", "aaaaaab"),
            ("bbbbacc", "cbc"),
        ]
    ],
)
def windows(x):
    s, t = x.split()
    if len(s) * len(t) > 100000:
        raise NotImplementedError
    return sum(
        sum(s[i + j] != c for j, c in enumerate(t)) == 1
        for i in range(len(s) - len(t) + 1)
    )


@task(
    1787,
    "The multiplicities must be one and two.",
    cases(
        *[(a, b, c) for a, b, c in product((1, 9), (2, 9), (1, 2, 4, 9))],
        (1, 1, 1),
        (2, 2, 2),
        (5, 6, 5),
    ),
)
def poor(x):
    return "Yes" if sorted(Counter(ints(x)).values()) == [1, 2] else "No"


@task(
    1824,
    "Test all ten antenna pairs with the given distance limit.",
    [
        lines(*a, k)
        for a in [
            (0, 1, 2, 3, 4),
            (2, 3, 7, 9, 11),
            (12, 30, 45, 89, 101),
            (0, 6, 7, 12, 123),
        ]
        for k in (0, 4, a[-1] - a[0] - 1, a[-1] - a[0], 123)
    ],
)
def antenna(x):
    *v, k = ints(x)
    return "Yay!" if all(b - a <= k for a, b in combinations(v, 2)) else ":("


def shop():
    rng = draw(1830)
    for i in range(14):
        a = [rng.randint(1, 70) for _ in range(i % 5 + 1)]
        b = [rng.randint(1, 95) for _ in range((i + 2) % 4 + 1)]
        discount = []
        for j in range(1 + i % 5):
            u, v = rng.randrange(len(a)), rng.randrange(len(b))
            discount.append((u + 1, v + 1, rng.randint(1, a[u] + b[v])))
        yield lines((len(a), len(b), len(discount)), a, b, *discount)


@task(
    1830,
    "Try every appliance pair with either no coupon or each single applicable coupon.",
    shop(),
)
def coupon(x):
    header, s, t, *rows = x.splitlines()
    n, m, r = ints(header)
    if r * n * m > 500000:
        raise NotImplementedError
    coupons = [ints(q) for q in rows]
    return min(
        a + b - max([0] + [c for u, v, c in coupons if (i, j) == (u, v)])
        for i, a in enumerate(ints(s), 1)
        for j, b in enumerate(ints(t), 1)
    )


@task(
    1902,
    "Compare both absolute distances. Use distinct locations with no ties.",
    cases(
        *[
            (x, a, b)
            for x in (1, 13, 70, 87, 312, 1000)
            for a, b in ((8, 60), (90, 5), (222, 300))
        ]
    ),
)
def nearer(x):
    x, a, b = ints(x)
    assert len({x, a, b}) == 3 and abs(x - a) != abs(x - b)
    return "A" if abs(x - a) < abs(x - b) else "B"


@task(
    1907,
    "Try every nonempty split and intersect the two letter sets.",
    [
        lines(len(s), s)
        for s in (
            "ab",
            "xy",
            "rr",
            "aba",
            "abba",
            "badbda",
            "caac",
            "abcdefgh",
            "abcab",
            "aac",
            "abbaaaabc",
            "abacaba",
            "abcabcabc",
            "xyzzxxyy",
        )
    ],
)
def cut(x):
    n, s = x.split()
    return max(len(set(s[:i]) & set(s[i:])) for i in range(1, int(n)))


def paints():
    rng = draw(1993)
    for n in range(2, 16):
        edges = list(combinations(range(1, n + 1), 2))
        links = rng.sample(edges, min(n - 1, len(edges)))
        ops = [
            (rng.randint(1, n), rng.randrange(4), rng.randint(1, 100))
            for _ in range(n // 2 + 1)
        ]
        yield lines((n, len(links)), *links, len(ops), *ops)


@task(
    1993,
    "Simulate each operation in order. Grow a set of vertices by one graph neighborhood per distance unit.",
    paints(),
)
def colors(x):
    header, *rows = x.splitlines()
    n, m = ints(header)
    if n > 100 or m > 200:
        raise NotImplementedError
    adj = [set() for _ in range(n + 1)]
    for e in rows[:m]:
        i, j = ints(e)
        adj[i].add(j)
        adj[j].add(i)
    c = [0] * (n + 1)
    for op in rows[m + 1 :]:
        j, d, v = ints(op)
        reached = {j}
        for _ in range(d):
            reached = reached.union(*(adj[k] for k in reached))
        for k in reached:
            c[k] = v
    return lines(*c[1:])


def ballots():
    rng = draw(2005)
    for n in range(1, 17):
        yield lines(n, *rng.choices(["a", "ba", "b", "xa", "x"], k=n))


@task(
    2005,
    "Count identical ballots and sort the complete set of winners by name.",
    ballots(),
)
def votes(x):
    n, *names = x.split()
    counts = Counter(names)
    best = max(counts.values())
    return lines(*sorted(k for k, v in counts.items() if v == best))
