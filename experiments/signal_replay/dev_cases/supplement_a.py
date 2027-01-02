"""First supplemental-panel checks. Problem IDs use the upstream training namespace."""

from itertools import combinations, product
from math import isqrt
from . import supplement, rng, singles, batches, ints, lines


@supplement(
    28,
    "Generate the requested decimal digit by repeated long division.",
    batches(
        [
            (1, 4, 1),
            (1, 4, 2),
            (1, 4, 3),
            (3, 7, 2),
            (1, 3, 4),
            (8, 9, 20),
            (123, 456, 8),
            (1, 10000, 4),
            (2, 15, 69),
            (999, 1000, 3),
        ]
    ),
)
def decimal_digit(x):
    n, *rows = x.splitlines()
    out = []
    for s in rows:
        a, d, r = ints(s)
        for j in range(r):
            q, a = divmod(10 * a, d)
        out.append(q)
    return lines(*out)


@supplement(
    60,
    "Try integers in order and count divisors in complementary pairs. All 12 inputs are covered already. Recheck their original labels and add no redundant inputs.",
    singles(*range(1, 13)),
)
def divisors(x):
    n = int(x)
    for v in range(1, 4097):
        count = sum(1 + (d * d != v) for d in range(1, isqrt(v) + 1) if v % d == 0)
        if count == n:
            return v
    raise AssertionError


def coin_cases():
    r = rng(68)
    for n in [1, 2, 3, 4, 4, 5, 6, 7, 8, 9, 10, 11]:
        yield lines(1, (n, r.randint(1, 7)), [r.randint(1, 8) for _ in range(n)])
    yield lines(2, (3, 2), (3, 4, 5), (4, 2), (2, 2, 3, 2))


@supplement(
    68,
    "Enumerate intervals satisfying the per-stack bound and maximize their sum.",
    coin_cases(),
)
def stacks(x):
    t, *rows = x.splitlines()
    result = []
    for j in range(0, len(rows), 2):
        n, k = ints(rows[j])
        a = ints(rows[j + 1])
        result.append(
            max(
                [0]
                + [
                    sum(a[u:v])
                    for u, v in combinations(range(n + 1), 2)
                    if max(a[u:v]) <= k
                ]
            )
        )
    return lines(*result)


@supplement(
    108,
    "Enumerate nonnegative cube and tetrahedral numbers up to the limit.",
    [lines(v, 0) for v in (1, 2, 3, 5, 8, 11, 16, 19, 24, 25, 33, 64, 99, 101, 1000)]
    + [lines(1, 10, 27, 35, 55, 78, 0)],
)
def spaceman(x):
    out = []
    for n in ints(x)[:-1]:
        best = 0
        for i in range(n + 1):
            if i**3 > n:
                break
            for j in range(n + 1):
                v = i**3 + j * (j + 1) * (j + 2) // 6
                if v > n:
                    break
                best = max(best, v)
        out.append(best)
    return lines(*out)


@supplement(
    179,
    "Count ordered integer allocations after subtracting the minimum from each coordinate.",
    [
        lines(1, (len(v), total), v)
        for v, total in [
            ([2], 4),
            ([1, 2], 4),
            ([3, 3], 6),
            ([4, 3, 2], 5),
            ([2, 2, 2], 12),
            ([1, 3, 1, 2], 9),
            ([3, 5, 1, 3], 18),
            ([2, 4], 10),
            ([4, 2, 5], 15),
            ([1, 1, 1, 1], 20),
        ]
    ],
)
def allocate(x):
    from math import comb

    it = iter(ints(x))
    out = []
    for _ in range(next(it)):
        k, m = next(it), next(it)
        remaining = m - sum(next(it) for _ in range(k))
        out.append(comb(remaining + k - 1, k - 1) % 1000000007 if remaining >= 0 else 0)
    return lines(*out)


@supplement(
    342,
    "Enumerate unordered pairs of distinct bit indices and sum the in-range values.",
    batches([1, 2, 3, 4, 6, 7, 8, 9, 16, 30, 62, 79, 99, 1025, 2**39, 10**18]),
)
def lucky(x):
    t, *a = ints(x)
    return lines(
        *(
            sum(
                2**u + 2**v
                for u, v in combinations(range(n.bit_length()), 2)
                if 2**u + 2**v <= n
            )
            % 1000000007
            for n in a
        )
    )


@supplement(
    370,
    "Sort nonnegative integers numerically and retain repeated values.",
    [
        lines(len(a), *a)
        for a in [
            (0,),
            (7,),
            (3, 2),
            (1, 1),
            (3, 1, 3),
            (9, 8, 7, 6, 5),
            (2, 10, 100, 3, 5),
            (1000000, 0, 999999),
            (88, 92, 18),
            (100, 22, 12, 100),
        ]
    ],
)
def order(x):
    n, *a = ints(x)
    return lines(*sorted(a))


@supplement(
    410,
    "Two strings share a nonempty substring exactly when they share a letter.",
    [
        lines(1, s, t)
        for s, t in [
            ("a", "a"),
            ("a", "b"),
            ("ab", "ba"),
            ("aabb", "b"),
            ("ax", "yb"),
            ("hello", "world"),
            ("xx", "axb"),
            ("abc", "xyz"),
            ("aaa", "bab"),
            ("silent", "listen"),
        ]
    ],
)
def common_letter(x):
    t, *words = x.split()
    return lines(
        *("YES" if set(a) & set(b) else "NO" for a, b in zip(words[::2], words[1::2]))
    )


@supplement(
    416,
    "Replace the year while preserving a zero-padded day.",
    singles(
        *(f"2017/01/{d:02d}" for d in (1, 2, 3, 5, 9, 10, 11, 12, 17, 21, 28, 30, 31))
    ),
)
def date(x):
    return "2018" + x.strip()[4:]


@supplement(
    458,
    "Take the longest common prefix of the binary labels of both nodes.",
    batches(
        [
            (1, 2),
            (2, 4),
            (10, 11),
            (17, 31),
            (26, 27),
            (12, 15),
            (7, 5),
            (8, 20),
            (33, 66),
            (100, 102),
            (999, 777),
            (10**18, 10**18 - 1),
        ]
    ),
)
def ancestor(x):
    from os.path import commonprefix

    t, *rows = x.splitlines()
    return lines(*(int(commonprefix([bin(k)[2:] for k in ints(s)]), 2) for s in rows))


@supplement(
    479,
    "Use division and remainders by four to write each nonnegative integer up to the sentinel.",
    [lines(v, -1) for v in (0, 1, 2, 3, 4, 6, 8, 9, 15, 16, 17, 63, 64, 555, 1000000)]
    + [lines(0, 4, 5, 99, -1)],
)
def quaternary(x):
    out = []
    for v in ints(x)[:-1]:
        digits = ""
        while v:
            v, d = divmod(v, 4)
            digits = str(d) + digits
        out.append(digits or "0")
    return lines(*out)


@supplement(
    645,
    "Enumerate all common nonempty substrings and break ties alphabetically.",
    [
        lines(1, len(v), v)
        for v in [
            ("a", "a"),
            ("abc", "bcd"),
            ("aaaa", "aaa", "aaaaa"),
            ("abca", "bacb"),
            ("zab", "zba"),
            ("tree", "trees", "treehouse"),
            ("race", "trace", "racetrack"),
            ("abc", "cba"),
            ("alpha", "aleph"),
            ("hello", "xelloy", "llo"),
        ]
    ],
)
def stem(x):
    t, *rows = x.splitlines()
    out = []
    for row in rows[1::2]:
        a, *rest = row.split()
        c = [
            a[u:v]
            for u, v in combinations(range(len(a) + 1), 2)
            if all(a[u:v] in t for t in rest)
        ]
        out.append(min(c, key=lambda s: (-len(s), s)))
    return lines(*out)


def directed():
    r = rng(652)
    for n in range(2, 14):
        rows = []
        for i in range(1, n + 1):
            e = [j for j in range(1, n + 1) if i != j and r.randrange(3) == 0]
            rows.append((i, len(e), *e))
        yield lines(n, *rows)


@supplement(
    652, "Record every listed arc in the corresponding matrix cell.", directed()
)
def matrix(x):
    n, *rows = x.splitlines()
    a = [[0] * int(n) for _ in rows]
    for s in rows:
        i, k, *edges = ints(s)
        for j in edges:
            a[i - 1][j - 1] = 1
    return lines(*a)


def permutations():
    r = rng(762)
    for n in (3, 4, 4, 5, 5, 5, 6, 6, 6, 7, 7, 7):
        yield lines((n, r.randint(1, n // 2)), r.sample(range(n), n))


@supplement(
    762,
    "Exhaust all permutations reachable within a small swap budget.",
    permutations(),
)
def swaps(x):
    n, m, *a = ints(x)
    assert sorted(a) == list(range(n))
    known = {tuple(a)}
    for i in range(m):
        nxt = set()
        for t in known:
            for p, q in combinations(range(n), 2):
                v = list(t)
                v[p], v[q] = v[q], v[p]
                nxt.add(tuple(v))
        known.update(nxt)
    return max(sum(abs(j - x) for j, x in enumerate(t)) for t in known)


@supplement(
    764,
    "Smallest digit count whose binary range includes the input.",
    singles(1, 2, 3, 5, 7, 8, 9, 15, 16, 17, 63, 64, 99, 1000, 10**18),
)
def needed(x):
    return int(x).bit_length()


def mod_examples():
    r = rng(807)
    for n in range(1, 13):
        m = 1 + n % 5
        yield lines(
            (n, m),
            [r.randint(1, 20) for _ in range(n)],
            [r.randint(1, 10) for _ in range(m)],
        )


@supplement(807, "Sum the remainders of all ordered cross-array pairs.", mod_examples())
def mods(x):
    head, a, b = x.splitlines()
    return sum(i % j for i, j in product(ints(a), ints(b)))
