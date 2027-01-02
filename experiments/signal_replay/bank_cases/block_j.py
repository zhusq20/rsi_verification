"""Additional small checks for questions 3325–3685."""

from collections import Counter
from itertools import combinations, product
from . import cases, draw, ints, lines, task


@task(
    3325,
    "Enumerate every distribution of the given number of doublings over the three integers.",
    [
        lines(a, k)
        for a in ((1, 1, 1), (3, 2, 1), (4, 10, 8), (5, 5, 6))
        for k in (1, 2, 3, 7)
    ],
)
def doubles(x):
    a, b, c, k = ints(x)
    return max(
        a * 2**i + b * 2**j + c * 2 ** (k - i - j)
        for i in range(k + 1)
        for j in range(k - i + 1)
    )


@task(
    3371,
    "Build a padded 32-character string and operate on the characters to check wraparound and leading zeroes.",
    cases(
        0,
        1,
        2,
        3,
        5,
        9,
        37,
        127,
        240,
        255,
        1023,
        65535,
        2**30,
        2**31 - 1,
        2**31,
        2**31 + 1,
        2**32 - 1,
    ),
)
def bits(x):
    v = f"{int(x):032b}"
    return lines(v, v.translate(str.maketrans("01", "10")), v[1:] + "0", "0" + v[:-1])


@task(
    3408,
    "Check the inclusive threshold at a sum of ten.",
    cases(*product((1, 2, 4, 7, 9), (1, 2, 5, 8, 9))),
)
def limited(x):
    s = sum(ints(x))
    return s if s < 10 else "error"


def plans():
    rng = draw(3416)
    for j in range(14):
        n = j % 7 + 1
        ends = rng.sample(range(1, 31), n * 2)
        jobs = [sorted(ends[i : i + 2]) for i in range(0, n * 2, 2)]
        yield lines(n, *jobs)
    yield lines(4, (1, 3), (4, 6), (7, 9), (10, 12))


@task(
    3416,
    "Try every subset of closed intervals, as in the touching-endpoint public example. All new endpoints are distinct.",
    plans(),
)
def schedule(x):
    n, *rows = x.splitlines()
    n = int(n)
    if n > 15:
        raise NotImplementedError
    jobs = sorted(map(ints, rows))
    return max(
        k
        for k in range(n + 1)
        for g in combinations(jobs, k)
        if all(a[1] < b[0] for a, b in zip(g, g[1:]))
    )


@task(
    3436,
    "Evaluate a valid postfix expression by recursive parsing from the final token, taking the right operand first.",
    cases(
        "2 3 +",
        "1 8 -",
        "10 10 -",
        "2 6 *",
        "2 1 + 4 *",
        "2 3 5 * -",
        "6 8 - 1 1 - *",
        "1 3 - 4 6 - *",
        "1 7 8 - -",
        "9 2 * 3 4 * +",
        "18 3 6 - +",
        "24 8 + 3 * 2 -",
        "32 25 9 - -",
    ),
)
def postfix(x):
    seq = iter(x.split()[::-1])

    def read_term():
        s = next(seq)
        if s.isdigit():
            return int(s)
        b = read_term()
        a = read_term()
        return {"+": a + b, "-": a - b, "*": a * b}[s]

    result = read_term()
    assert list(seq) == []
    return result


@task(
    3437,
    "Compare the two letters at every index.",
    [
        lines(a, b)
        for a, b in (
            ("a", "b"),
            ("z", "z"),
            ("aa", "bb"),
            ("aba", "aaa"),
            ("abc", "bca"),
            ("zxz", "zwz"),
            ("aaaa", "baab"),
            ("apple", "apply"),
            ("xyz", "ayz"),
            ("abc", "cbc"),
            ("abc", "abc"),
            ("qpzw", "xxzw"),
            ("a" * 80, "z" * 80),
        )
    ],
)
def operations(x):
    a, b = x.split()
    return sum(u != v for u, v in zip(a, b, strict=True))


@task(
    3568,
    "Build each possible five-digit palindrome once from its first three digits.",
    cases(
        (10000, 10000),
        (10000, 10001),
        (10001, 10001),
        (10101, 10201),
        (13231, 13238),
        (23456, 32459),
        (12345, 23456),
        (12320, 12328),
        (22222, 22222),
        (50000, 51000),
        (99997, 99999),
        (10000, 99999),
    ),
)
def count(x):
    a, b = ints(x)
    return sum(a <= int(t + t[1::-1]) <= b for t in map(str, range(100, 1000)))


@task(
    3614,
    "Pay the full first fare and half the even second fare.",
    cases(*product((1, 7, 9, 91), (2, 4, 32, 94, 100))),
)
def cost(x):
    a, b = ints(x)
    assert b % 2 == 0
    return a + b // 2


@task(
    3657,
    "Enumerate palindromic windows with multiplicity in both strings and multiply the counts for each shared word.",
    [
        lines(a, b)
        for a, b in (
            ("A", "A"),
            ("A", "B"),
            ("AAA", "AA"),
            ("ABC", "BA"),
            ("ABBA", "ABBAC"),
            ("BAA", "AAB"),
            ("ACA", "CAC"),
            ("XYXYY", "XYY"),
            ("ABCD", "DCBA"),
            ("AXA", "AA"),
            ("XZXZX", "ZXZX"),
            ("BCA", "RTY"),
            ("CCDCDD", "CCDD"),
        )
    ],
)
def pal(x):
    def count(s):
        if len(s) > 120:
            raise NotImplementedError
        return Counter(
            w
            for i in range(len(s))
            for j in range(i + 1, len(s) + 1)
            if (w := s[i:j]) == w[::-1]
        )

    a, b = map(count, x.split())
    return sum(a[k] * b[k] for k in a)


@task(
    3658,
    "Count each positive integer whose decimal length is odd.",
    cases(
        1,
        2,
        7,
        8,
        9,
        10,
        12,
        21,
        89,
        98,
        99,
        100,
        103,
        109,
        249,
        655,
        998,
        999,
        1000,
        1001,
        9999,
        10000,
        12345,
        99999,
        100000,
    ),
)
def lengths(x):
    return sum(len(str(i)) % 2 for i in range(1, int(x) + 1))


@task(
    3665,
    "Take the union of all length-k segments that contain the specified stone.",
    cases(*product((1, 2, 3, 8, 16, 100), (0, 3, 97))),
)
def positions(x):
    k, p = ints(x)
    return sorted({start + d for start in range(p - k + 1, p + 1) for d in range(k)})


@task(
    3685,
    "Each nonempty axis of travel must have both directions because each distance is positive and individually adjustable.",
    cases(
        "E",
        "NS",
        "SE",
        "WE",
        "WN",
        "NWSE",
        "NEWS",
        "SSSS",
        "EEW",
        "SNW",
        "WSNES",
        "NSNSSE",
        "WEWEW",
        "SSSN",
        "NWESSSW",
        "ESEWWW",
        "NSWNSNW",
    ),
)
def home(x):
    s = set(x.strip())
    return "Yes" if s in (set("NS"), set("EW"), set("NSEW")) else "No"
