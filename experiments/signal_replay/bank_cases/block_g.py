"""Independent answer functions for tasks 2043–2472."""

from itertools import combinations
from math import comb
from . import arrays, cases, draw, ints, lines, task


@task(
    2043,
    "For each length assign three to every term, then distribute the remaining units over ordered positions.",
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
        15,
        16,
        20,
        23,
        26,
        27,
        29,
        33,
        44,
        60,
        77,
        100,
        151,
        1999,
        2000,
    ),
)
def sequences(x):
    s = int(x)
    return sum(comb(s - 2 * k - 1, k - 1) for k in range(1, 1 + s // 3)) % (10**9 + 7)


@task(
    2045,
    "Fill the alternating character positions of a new string separately.",
    [
        lines(a, b)
        for a, b in [
            ("a", "b"),
            ("z", "z"),
            ("xy", "v"),
            ("yz", "za"),
            ("aaa", "bb"),
            ("xyy", "paa"),
            ("uop", "uop"),
            ("qazp", "xsw"),
            ("xy", "x"),
            ("math", "num"),
            ("zzz", "zz"),
            ("abcd", "efgh"),
            ("a" * 50, "b" * 49),
        ]
    ],
)
def weave(x):
    a, b = x.split()
    assert len(a) - len(b) in (0, 1)
    out = [""] * (len(a) + len(b))
    out[::2] = a
    out[1::2] = b
    return "".join(out)


@task(
    2059,
    "Try every triple of positions. Keep three distinct colors with unequal adjacent gaps.",
    [
        lines(len(s), s)
        for s in (
            "R",
            "GB",
            "RGB",
            "RGG",
            "GGGG",
            "GRBB",
            "RGBRGB",
            "RBGRR",
            "RRRBG",
            "BGBRR",
            "GBBGRG",
            "GRRGBB",
            "GBRRGBR",
            "GRBRRGBRGB",
        )
    ],
)
def triples(x):
    n, s = x.split()
    if int(n) > 140:
        raise NotImplementedError
    return sum(
        len({s[i], s[j], s[k]}) == 3 and j - i != k - j
        for i, j, k in combinations(range(int(n)), 3)
    )


@task(
    2063,
    "List every ordered pair on short inputs. Check the large example by counting whole cycles of remainders.",
    cases(*[(n, k) for n in (1, 2, 3, 4, 7, 12, 21) for k in (0, n // 2, n - 1)]),
)
def remainder(x):
    n, k = ints(x)
    z = 0
    for b in range(1, n + 1):
        q, t = divmod(n + 1, b)
        z += q * max(0, b - k) + max(0, t - k) - (k == 0)
    if n <= 1000:
        assert z == sum(a % b >= k for a in range(1, n + 1) for b in range(1, n + 1))
    return z


@task(
    2126,
    "Append each integer and reverse the entire list after every append.",
    arrays(
        [list(range(n)) for n in range(1, 14)]
        + [(1, 2, 1, 1), (1, 2, 3, 4, 5, 6, 7), (10**9, 2, 0)]
    ),
)
def reverse(x):
    n, *a = ints(x)
    if n > 3000:
        raise NotImplementedError
    b = []
    for v in a:
        b.append(v)
        b.reverse()
    return b


@task(
    2207,
    "Try every starting position for the second string and check every letter in the overlap.",
    [
        lines(len(a), a, b)
        for a, b in [
            ("a", "a"),
            ("a", "x"),
            ("ab", "ba"),
            ("aa", "ab"),
            ("ab", "ab"),
            ("aa", "bb"),
            ("abc", "bca"),
            ("foo", "oof"),
            ("adad", "dada"),
            ("zzzz", "zzzz"),
            ("abcab", "abcaa"),
            ("xaxx", "axxy"),
            ("axaa", "aabb"),
        ]
    ],
)
def overlap(x):
    n, a, b = x.split()
    n = int(n)
    assert n == len(a) == len(b)
    return next(
        n + d for d in range(n + 1) if all(a[i] == b[i - d] for i in range(d, n))
    )


@task(
    2227,
    "Charge the applicable price separately for each night of the stay.",
    [
        lines(n, k, rate, rate - 1)
        for n, k in (
            (1, 2),
            (2, 2),
            (10, 1),
            (11, 10),
            (12, 15),
            (1000, 3),
            (10000, 10000),
        )
        for rate in (4, 10000)
    ],
)
def nightly(x):
    n, k, first, later = ints(x)
    return sum(first if i <= k else later for i in range(1, n + 1))


@task(
    2406,
    "Complete the four legal dates. Add one word per remaining day.",
    cases(22, 23, 24, 25),
)
def date(x):
    d = int(x)
    assert 22 <= d <= 25
    return "Christmas" + " Eve" * (25 - d)


def perms():
    rng = draw(2417)
    for n in range(1, 15):
        yield rng.sample(range(1, n + 1), n)
    yield list(range(12, 0, -1))
    yield list(range(1, 12))


@task(2417, "Compare each value with the minimum of its full prefix.", arrays(perms()))
def records(x):
    n, *a = ints(x)
    if n > 1000:
        raise NotImplementedError
    return sum(v == min(a[: i + 1]) for i, v in enumerate(a))


@task(
    2435,
    "Use the higher of two available ratings, otherwise the faster sprint. Allow ties for each rule.",
    cases(
        *[
            (a, b, i, j)
            for a, b in ((3, 5), (9, 9), (11, 2))
            for i, j in (
                (-1, -1),
                (-1, 33),
                (66, -1),
                (5, 4),
                (1, 2),
                (100, 100),
                (0, 0),
            )
        ]
    ),
)
def run(x):
    t, u, r, s = ints(x)
    delta = u - t if -1 in (r, s) else r - s
    return "Alice" if delta > 0 else "Bob" if delta < 0 else "Draw"


@task(
    2470,
    "Check whether any nonempty prefix repeated twice equals the entire string.",
    [
        lines(len(a), a)
        for a in (
            "a",
            "aa",
            "ab",
            "aba",
            "abb",
            "abaaba",
            "ababab",
            "xyxy",
            "xyzxyz",
            "zzzz",
            "zxyx",
            "xaaxyx",
            "abccba",
            "abcdabcd",
        )
    ],
)
def repeated(x):
    n, s = x.split()
    return "Yes" if any(s[:i] * 2 == s for i in range(1, int(n) + 1)) else "No"


@task(
    2472,
    "Use an exact minimum-coin recurrence for small amounts.",
    cases(
        1,
        2,
        4,
        5,
        6,
        9,
        10,
        11,
        12,
        15,
        19,
        20,
        23,
        24,
        25,
        26,
        29,
        35,
        37,
        44,
        49,
        50,
        63,
        99,
        123,
        313,
    ),
)
def change(x):
    v = int(x)
    if v > 100000:
        raise NotImplementedError
    dp = [0]
    for i in range(1, v + 1):
        dp.append(1 + min(dp[i - j] for j in (1, 5, 10, 25) if j <= i))
    return dp[v]
