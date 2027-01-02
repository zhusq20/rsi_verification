"""Small unique-output checks on arrays, graphs and strings."""

from collections import Counter
from functools import lru_cache
from itertools import combinations, product
from . import task, rng, batches, singles, lines, ints


@task(
    153,
    "Check containment of all five lowercase vowels.",
    [
        lines(len(s), s)
        for s in [
            "a",
            "aeiou",
            "euaio",
            "aaabbbb",
            "aeioub",
            "xyz",
            "aeiu",
            "ou",
            "yuiop",
            "abcdefghijklmnopqrstuvwxyz",
            "aaaaaaeeiioou",
        ]
    ],
)
def vowels(x):
    n, s = x.split()
    return "YES" if set("aeiou") <= set(s) else "NO"


@task(
    154,
    "Use empty words for consecutive spaces. Ignore the terminal line.",
    [
        lines(s, "END OF INPUT")
        for s in [
            "a",
            "a  b",
            "Alpha beta",
            "x   y",
            "a bb ccc",
            "a x   u",
            "abcdefghi B",
            "mmm  c",
            "Hello  world",
            "hi there",
        ]
    ]
    + [lines("I am", "not  alone", "END OF INPUT")],
)
def words(x):
    return lines(
        *("".join(str(len(z)) for z in t.split(" ")) for t in x.splitlines()[:-1])
    )


@task(
    156,
    "Subtract required study days or return minus one if short.",
    [
        lines((n, len(a)), a)
        for n, a in [
            (1, [1]),
            (1, [2]),
            (3, [1, 1, 1]),
            (3, [1, 2]),
            (4, [1, 1]),
            (8, [4, 3, 2]),
            (12, [3, 2]),
            (999999, [10000]),
            (17, [4, 4, 8]),
            (100, [50, 49]),
        ]
    ],
)
def holiday(x):
    n, m, *a = ints(x)
    return max(-1, n - sum(a))


@task(
    162,
    "Strip all factors of two from each value, then sum the remaining odd numbers.",
    batches([1, 2, 3, 4, 5, 8, 16, 27, 32, 60, 99, 204, 999]),
)
def odd(x):
    t, *a = ints(x)
    return lines(*(sum(i // (i & -i) for i in range(1, n + 1)) for n in a))


@task(
    164,
    "Count production times not exceeding T.",
    singles(
        (1, 1, 1),
        (20, 2, 1),
        (20, 20, 20),
        (2, 2, 10),
        (4, 5, 20),
        (4, 5, 19),
        (3, 2, 5),
        (3, 2, 6),
        (1, 20, 20),
        (9, 3, 8),
        (9, 2, 18),
    ),
)
def cookies(x):
    a, b, t = ints(x)
    return sum(b for _ in range(a, t + 1, a))


def directed():
    r = rng(168)
    for n in [1, 2, 2, 3, 3, 4, 4, 5, 6, 7, 8, 9]:
        yield lines(
            (n, r.randint(1, 15)),
            *([r.randint(0, 1) if j != i else 0 for i in range(n)] for j in range(n)),
        )
    yield lines((3, 61), (0, 1, 1), (1, 0, 1), (1, 1, 0))


@task(
    168,
    "Propagate the number of walks ending at each vertex for each successive step.",
    directed(),
)
def paths(x):
    h, *rows = x.splitlines()
    n, k = ints(h)
    if k > 200:
        raise NotImplementedError
    a = list(map(ints, rows))
    counts = [1] * n
    for i in range(k):
        counts = [
            sum(t * v for t, v in zip(counts, col)) % 1000000007 for col in zip(*a)
        ]
    return sum(counts) % 1000000007


def chef_rows():
    r = rng(169)
    for n in [1, 2, 2, 3, 3, 4, 5, 6, 7, 8, 9]:
        chefs = [s for s in "aBbcdeXYZ"[:n]]
        roster = [(c, r.choice(["A", "B", "C", "BB"])) for c in chefs]
        emails = r.choices(chefs, k=n + 2)
        yield lines((n, len(emails)), *roster, *emails)


@task(
    169,
    "Count votes for countries and chefs separately, breaking ties by ASCII order.",
    chef_rows(),
)
def chefs(x):
    h, *rows = x.splitlines()
    n, m = ints(h)
    country = dict(r.split() for r in rows[:n])
    mail = rows[n:]

    def first(data):
        c = Counter(data)
        return min(c, key=lambda k: (-c[k], k))

    return lines(first(country[t] for t in mail), first(mail))


def sets():
    r = rng(170)
    for i in range(1, 13):
        a, b = [sorted(r.sample(range(16), r.randint(1, i))) for j in range(2)]
        yield lines(len(a), a, len(b), b)
    yield lines(1, [0], 1, [0])


@task(170, "Form the mathematical union and sort in increasing order.", sets())
def union(x):
    n, a, m, b = x.splitlines()
    return lines(*sorted(set(ints(a) + ints(b))))


def magic():
    r = rng(178)
    for n in range(1, 13):
        a = list("abcdefghijkl"[:n])
        links = list(combinations(a, 2))
        spells = r.sample(links, r.randint(0, len(links)))
        yield lines(n, *[(k, r.randint(1, 40)) for k in a], len(spells), *spells)


@task(
    178,
    "For each ingredient search its entire connected component for the cheapest substitute.",
    magic(),
)
def meal(x):
    n, *rows = x.splitlines()
    n = int(n)
    cost = {s: int(v) for s, v in (row.split() for row in rows[:n])}
    edges = list(t.split() for t in rows[n + 1 :])
    total = 0
    for item in cost:
        linked = {item}
        while True:
            items = {v for e in edges if linked.intersection(e) for v in e} - linked
            if not items:
                break
            linked.update(items)
        total += min(cost[i] for i in linked)
    return total


@task(
    179,
    "Keep first occurrences in each individual subject list.",
    batches(
        [
            "aa",
            "a a a a",
            "b a b",
            "a b c d",
            "abc abc abc",
            "x q z q x q",
            "red orange red",
            "fff aa bbb bbb",
            "ba ab aa bb b",
        ]
    ),
)
def unique(x):
    t, *rows = x.splitlines()
    return lines(*(list(dict.fromkeys(row.split())) for row in rows))


@task(
    189,
    "Each integer 1 through N appears in exactly half the subsets.",
    batches([1, 2, 4, 5, 7, 10, 17, 20, 32, 39, 42]),
)
def subsets(x):
    t, *a = ints(x)
    return lines(*(sum(range(n + 1)) * 2 ** (n - 1) for n in a))


@task(
    190,
    "Return the single number occurring exactly once.",
    singles(
        (0, 1, 0),
        (-1, -1, 1),
        (2, 1, 1),
        (3, 5, 5),
        (3, 3, 5),
        (100, -100, 100),
        (0, 0, -3),
        (7, 0, 7),
        (-100, 100, 100),
        (-5, -4, -4),
    ),
)
def single(x):
    return next(k for k, n in Counter(ints(x)).items() if n == 1)


def books():
    r = rng(193)
    for n in range(1, 12):
        m = r.randint(1, n + 1)
        a, b = [[r.randint(1, 12) for i in range(size)] for size in (n, m)]
        yield lines((n, m, r.randint(1, 7 * (n + m))), a, b)
    yield lines((2, 2, 4), (9, 1), (2, 2))


@task(193, "Enumerate every pair of prefix lengths within the reading budget.", books())
def read_books(x):
    h, a, b = x.splitlines()
    n, m, k = ints(h)
    a, b = ints(a), ints(b)
    return max(
        i + j
        for i, j in product(range(n + 1), range(m + 1))
        if sum(a[:i]) + sum(b[:j]) <= k
    )


@task(
    194,
    "Minimax over all balanced splits into two equal weighed groups and the unweighed group.",
    batches([2, 3, 4, 5, 8, 9, 10, 13, 27, 28, 42, 63, 81, 82, 120]),
)
def scale(x):
    @lru_cache(None)
    def tries(n):
        return (
            0
            if n <= 1
            else 1 + min(max(tries(a), tries(n - 2 * a)) for a in range(1, n // 2 + 1))
        )

    t, *a = ints(x)
    return lines(*(tries(v) for v in a))


@task(
    195,
    "Sum sticker counts from one to N using the triangular-number identity.",
    batches([1, 3, 5, 6, 8, 9, 29, 1000, 50000, 100000000]),
)
def stickers(x):
    t, *a = ints(x)
    return lines(*(n * (n + 1) // 2 for n in a))
