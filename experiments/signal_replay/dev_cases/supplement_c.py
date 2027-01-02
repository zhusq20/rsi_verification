"""Small supplemental instances constructed from the task statements."""

from functools import cache
from itertools import combinations
from string import ascii_lowercase
from . import supplement, lines, ints, rng, batches, singles


@supplement(
    2274,
    "Count the distinct prime divisors by removing all copies of each divisor before continuing.",
    batches(
        [
            (2, 3, 1),
            (4, 9, 1),
            (10, 10, 2),
            (12, 16, 2),
            (30, 35, 3),
            (21, 29, 4),
            (210, 220, 4),
            (2300, 2320, 5),
            (2, 100, 2),
            (2, 32, 1),
            (1024, 1031, 1),
        ]
    ),
)
def k_primes(x):
    def size(z):
        count = 0
        p = 2
        while p * p <= z:
            if z % p == 0:
                count += 1
                while z % p == 0:
                    z //= p
            p += 1
        return count + (z > 1)

    n, *rows = x.splitlines()
    return lines(
        *(sum(size(z) == k for z in range(a, b + 1)) for a, b, k in map(ints, rows))
    )


@supplement(
    2317,
    "Generate Fibonacci values directly. Avoid ranges containing 1, for which multiplicity may be ambiguous.",
    batches(
        [
            (2, 3),
            (3, 4),
            (4, 4),
            (4, 5),
            (5, 8),
            (7, 12),
            (13, 34),
            (20, 55),
            (200, 400),
            (46368, 100000),
        ]
    ),
)
def fibonacci(x):
    n, *rows = x.splitlines()

    def solve(a, b):
        u, v = 2, 3
        count = 0
        while u <= b:
            count += u >= a
            u, v = v, u + v
        return "VALID" if count % 2 == 0 else "INVALID"

    return lines(*(solve(*ints(r)) for r in rows))


def polygons():
    for n in [1, 2, 3, 4, 5, 10, 15, 33, 50, 123, 999]:
        p = [(0, 0), (0, n), (n, 0)]
        if n % 2 == 0:
            p = [(0, 0), (0, n), (n + 1, n), (n + 1, 0)]
        if n in [5, 15, 33]:
            p = [(0, 0), (0, n), (1, n), (1, 1), (n, 1), (n, 0)]
        yield lines(len(p), *p, 0)


@supplement(
    2335,
    "Compute the signed area of clockwise triangles, rectangles and simple L-shaped polygons with integer cross products.",
    polygons(),
)
def area(x):
    it = iter(ints(x))
    out = []
    while n := next(it):
        points = [(next(it), next(it)) for i in range(n)]
        double = sum(
            b * c - a * d for (a, b), (c, d) in zip(points, points[1:] + points[:1])
        )
        assert double > 0
        out.append((len(out) + 1, f"{double / 2:.1f}"))
    return lines(*out)


@supplement(
    2359,
    "Pick the first maximum in alphabetical order and match it against both club names.",
    singles(
        "q",
        "c",
        "u",
        "d",
        "bbbb",
        "ussuus",
        "bhhbbh",
        "accaa",
        "zryzz",
        "xyzw",
        "abcde",
        "headrush",
        "cubingclub",
    ),
)
def club(x):
    c = max(ascii_lowercase, key=x.count)
    a = c in "headrush"
    b = c in "cubingclub"
    return (
        "Thanks both"
        if a and b
        else "Thanks head rush"
        if a
        else "Thanks cubing club"
        if b
        else "none"
    )


@supplement(
    2426,
    "Count complete rows and columns of axis-aligned tiles of fixed orientation.",
    [
        lines((h, w), (a, b))
        for h, w, a, b in [
            (1, 1, 1, 1),
            (3, 7, 1, 3),
            (4, 4, 2, 2),
            (7, 8, 7, 5),
            (5, 7, 3, 2),
            (5, 7, 2, 3),
            (12, 12, 4, 3),
            (10, 11, 3, 4),
            (22, 3, 3, 2),
            (15, 16, 15, 16),
            (9, 11, 5, 6),
        ]
    ],
)
def tiles(x):
    h, w, a, b = ints(x)
    return h * w - (h // a) * (w // b) * a * b


@supplement(
    2483,
    "Peel matching ends and otherwise try adding a character at either end, retaining the minimum.",
    [
        lines(1, len(s), s)
        for s in (
            "aba",
            "abc",
            "AaA",
            "1122",
            "aBcdefg",
            "12221",
            "abbaaa",
            "a1b2c3",
            "ABCDEBCA",
            "qwerty",
            "1223aba2321",
            "a" * 19 + "b",
        )
    ],
)
def inserts(x):
    @cache
    def cost(s):
        if len(s) <= 1:
            return 0
        if s[0] == s[-1]:
            return cost(s[1:-1])
        return 1 + min(cost(s[:-1]), cost(s[1:]))

    n, *rows = x.splitlines()
    return lines(*(cost(s) for s in rows[1::2]))


@supplement(
    2493,
    "Count factors of five for each term separately, including repeated factors.",
    [lines(n, 0) for n in [1, 3, 5, 9, 10, 23, 24, 25, 26, 125, 625, 20000]]
    + [lines(3, 5, 25, 125, 0)],
)
def zeros(x):
    def solve(n):
        value = 0
        for i in range(1, n + 1):
            while not i % 5:
                value += 1
                i //= 5
        return value

    return lines(*(solve(n) for n in ints(x)[:-1]))


def social_cases():
    r = rng(2557)
    for n in range(2, 14):
        pairs = list(combinations(range(n), 2))
        edges = r.sample(pairs, r.randrange(min(2 * n, len(pairs)) + 1))
        queries = r.sample(pairs, min(n, len(pairs)))
        yield lines((n, len(edges)), *edges, len(queries), *queries)


@supplement(
    2557,
    "Explore the undirected graph from each query source independently.",
    social_cases(),
)
def social(x):
    it = iter(ints(x))
    n, m = next(it), next(it)
    adj = [set() for i in range(n)]
    for _ in range(m):
        a, b = next(it), next(it)
        adj[a].add(b)
        adj[b].add(a)
    out = []
    for i in range(next(it)):
        a, b = next(it), next(it)
        seen = {a}
        q = [a]
        for j in q:
            for t in adj[j] - seen:
                q.append(t)
                seen.add(t)
        out.append("yes" if b in seen else "no")
    return lines(*out)


@supplement(
    2572,
    "Use the one-based index of every letter, including duplicates.",
    singles(
        "a",
        "z",
        "aa",
        "bb",
        "hello",
        "zzzz",
        "qwerty",
        "banana",
        "weight",
        "azaz",
        ascii_lowercase,
        "b" * 1000,
    ),
)
def weight(x):
    return sum(ascii_lowercase.index(c) + 1 for c in x.strip())


def shots():
    r = rng(2745)
    for n in range(1, 13):
        times = r.sample(range(100), n)
        yield lines(
            n,
            *[
                (t, [-3, 0, 4][n % 3] if t == max(times) else r.randint(-9, 9))
                for t in times
            ],
        )


@supplement(
    2745,
    "Select the latest record and reverse the side. The displayed example has a trailing line beyond n that does not alter the answer. All new times are distinct.",
    shots(),
)
def direction(x):
    n, *rows = x.splitlines()
    t, p = max(map(ints, rows[: int(n)]))
    return ("Right" if p < 0 else "Left" if p > 0 else "Either") + " Corner"


@supplement(
    2822,
    "Convert seconds with successive integer quotient and remainder operations.",
    singles(
        0,
        1,
        8,
        15,
        59,
        60,
        61,
        99,
        600,
        3599,
        3600,
        3601,
        3605,
        3610,
        3661,
        8765,
        86399,
        86400,
    ),
)
def hms(x):
    h, k = divmod(int(x), 3600)
    m, s = divmod(k, 60)
    return f"{h}:{m}:{s}"


@supplement(
    3065,
    "Check each letter against all preceding letters.",
    singles(
        "aa",
        "ab",
        "ba",
        "zz",
        "aab",
        "hello",
        "xyz",
        "abca",
        "alphabet",
        "angle",
        ascii_lowercase,
        ascii_lowercase[:-1] + "a",
    ),
)
def different(x):
    s = x.strip()
    return "yes" if all(c not in s[:i] for i, c in enumerate(s)) else "no"


@supplement(
    3097,
    "Find the largest common square side by exhaustive search, following the equal-square interpretation in the public example. New rectangles have integral aspect ratios so both interpretations agree.",
    batches(
        [
            (1, 1),
            (1, 2),
            (2, 1),
            (3, 3),
            (2, 8),
            (12, 3),
            (11, 77),
            (15, 105),
            (10000, 100),
            (10000, 10000),
            (3, 9999),
        ]
    ),
)
def squares(x):
    n, *rows = x.splitlines()

    def solve(a, b):
        side = max(i for i in range(1, min(a, b) + 1) if a % i == b % i == 0)
        return a * b // side**2

    return lines(*(solve(*ints(r)) for r in rows))


@supplement(
    3249,
    "Count subsets by including or omitting each city, then exclude the empty set. Reduce modulo 1000000007.",
    batches([1, 3, 4, 6, 8, 15, 30, 31, 32, 1000, 100000, 10**12]),
)
def subsets(x):
    p = 10**9 + 7
    return lines(*((pow(2, n, p) - 1) % p for n in ints(x)[1:]))


@supplement(
    3339,
    "Count letters over the entire input after converting to lower case.",
    singles(
        "Yes.",
        "A cat.",
        "Zebra.",
        "Is it?",
        "Good.\nYes!",
        "No, I cannot.",
        "Hello world.",
        "The last line.\nThe next line.",
        "THE QUICK BROWN FOX JUMPS OVER THE LAZY DOG.",
        "One! Two? Three.",
        "Four.\nFive.\nSIX.",
    ),
)
def letters(x):
    return lines(*(f"{c} : {x.lower().count(c)}" for c in ascii_lowercase))


@supplement(
    3503,
    "Enumerate every split, both orientations of each part and both concatenation orders. Count distinct strings.",
    batches(
        [
            "ab",
            "zz",
            "aba",
            "abb",
            "bbc",
            "aabb",
            "ababb",
            "abcab",
            "aaaaaaa",
            "abcdxy",
            "monkey",
            "abbaabba",
            "abcdef" * 12,
        ]
    ),
)
def trains(x):
    n, *rows = x.splitlines()

    def solve(s):
        configs = set()
        for i in range(1, len(s)):
            for a in (s[:i], s[:i][::-1]):
                for b in (s[i:], s[i:][::-1]):
                    configs.update([a + b, b + a])
        return len(configs)

    return lines(*(solve(s) for s in rows))
