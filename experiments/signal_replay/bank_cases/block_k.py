"""Supplementary checks for tasks 3712–4001."""

from itertools import combinations, permutations, product
from . import arrays, cases, draw, ints, lines, task


@task(
    3712,
    "List the possible powers up to 1000. Bases above 31 or exponents above nine add no new values.",
    cases(
        1,
        2,
        3,
        4,
        5,
        7,
        8,
        9,
        11,
        15,
        16,
        25,
        27,
        31,
        32,
        33,
        51,
        64,
        81,
        127,
        343,
        999,
        1000,
    ),
)
def powers(x):
    n = int(x)
    return max(v for i in range(1, 32) for j in range(2, 10) if (v := i**j) <= n)


@task(
    3732,
    "Try each possible number of four-legged animals.",
    cases(
        *[
            (i, j)
            for i in (1, 2, 6, 12, 24)
            for j in (i, 2 * i, 2 * i + 1, 3 * i, 4 * i)
        ]
    ),
)
def legs(x):
    n, v = ints(x)
    return "Yes" if any(2 * (n - j) + 4 * j == v for j in range(n + 1)) else "No"


@task(
    3736,
    "Accumulate the decimal value modulo nine using one digit at a time.",
    cases(
        0,
        1,
        8,
        9,
        10,
        16,
        17,
        18,
        21,
        27,
        92,
        108,
        999,
        1000,
        1002,
        "9" * 70,
        "9" * 41 + "4",
        "123" * 90,
    ),
)
def nine(x):
    rem = 0
    for c in x.strip():
        rem = (10 * rem + int(c)) % 9
    return "Yes" if rem == 0 else "No"


@task(
    3768,
    "Compare with the two ordered bounds independently. Do not sort reversed endpoints.",
    cases(*product((-100, -1, 4), (1, 4, 100), (-1, 1, 4))),
)
def bounds(x):
    a, b, c = ints(x)
    return "Yes" if a <= c <= b else "No"


def periods(n, bits):
    # After n operations the word is complemented, and after 2n it returns.
    # At period d|2n not dividing n, a free d/2-bit prefix alternates with
    # its complement. Count words <=bits by their prefix, then remove shorter periods.
    counts = {}
    for d in range(2, 2 * n + 1, 2):
        if (2 * n) % d or n % d == 0:
            continue
        p = bits[: d // 2]
        inv = p.translate(str.maketrans("01", "10"))
        candidate = ((p + inv) * ((n + d - 1) // d))[:n]
        count = int(p, 2) + int(candidate <= bits)
        counts[d] = count - sum(c for k, c in counts.items() if d % k == 0)
    assert sum(counts.values()) == int(bits, 2) + 1
    return sum(i * q for i, q in counts.items()) % 998244353


@task(
    3818,
    "Simulate until the original word returns and check against exact counts of periodic words. Use those counts for the large example.",
    [
        lines(n, f"{v:0{n}b}")
        for n in (1, 2, 3, 4, 5, 6, 9)
        for v in (0, 1, (1 << n) - 1, 1 << (n - 1))
    ],
)
def return_sum(x):
    length, bits = x.split()
    n = int(length)
    if n > 80:
        raise NotImplementedError
    z = periods(n, bits)
    if n < 12:
        total = 0
        for start in range(int(bits, 2) + 1):
            v = start
            for j in range(1, 2 * n + 1):
                v = v // 2 + (0 if v % 2 else 2 ** (n - 1))
                if v == start:
                    total += j
                    break
            else:
                raise AssertionError
        assert total == z
    return z


@task(
    3887,
    "Complete the four legal combinations. A liar reverses the second assertion.",
    cases(*product("HD", repeat=2)),
)
def honest(x):
    a, b = x.split()
    assert a in "HD" and b in "HD"
    return b if a == "H" else {"H": "D", "D": "H"}[b]


def intervals():
    rng = draw(3891)
    for n in range(1, 14):
        s = "".join(rng.choices("ab", k=n))
        q = [
            (0, n - 1, "a"),
            (n // 2, n - 1, "b"),
            (0, n - 1, s),
            (0, n - 1, "aa"),
            (0, n - 1, "ba"),
            (0, 0, "xy"),
        ]
        yield lines((s, len(q)), *q)


@task(
    3891,
    "Try every valid starting point within the closed interval and allow overlapping matches.",
    intervals(),
)
def matches(x):
    h, *rows = x.splitlines()
    s, count = h.split()
    if len(s) * int(count) > 100000:
        raise NotImplementedError
    answer = []
    for r in rows:
        a, b, v = r.split()
        answer.append(
            sum(s.startswith(v, j) for j in range(int(a), int(b) - len(v) + 2))
        )
    return lines(*answer)


@task(
    3895,
    "Walking between the extremes is necessary and covers all intermediate houses.",
    arrays(
        [
            (1,),
            (0,),
            (1000,),
            (5, 5),
            (1, 2),
            (10, 0),
            (4, 7, 6),
            (8, 4, 3, 2, 5),
            (7, 7, 7),
            (9, 1, 9, 8),
            (120, 71, 130),
            (1000, 1, 0, 4, 11),
        ]
    ),
)
def travel(x):
    n, *a = ints(x)
    return max(a) - min(a)


@task(
    3917,
    "Generate the six possible three-letter cycles. Avoiding repeats at distances one and two forces a cycle, and every longer palindrome contains a short one.",
    cases(
        "a",
        "ab",
        "aa",
        "aaa",
        "bca",
        "aabc",
        "abbac",
        "abcabc",
        "abaaba",
        "ccbbbbaa",
        "aabbcc",
        "cabbb",
        "cbaaa",
        "aabbbccc",
        "cccbbbaa",
        "ccaaacc",
    ),
)
def rearrange(x):
    s = x.strip()
    return (
        "YES"
        if any(
            sorted(("".join(p) * (len(s) // 3 + 1))[: len(s)]) == sorted(s)
            for p in permutations("abc")
        )
        else "NO"
    )


def towns():
    for edges in combinations(combinations((1, 2, 3, 4), 2), 3):
        if len(set().union(*map(set, edges))) == 4:
            yield lines(*edges)


@task(
    3926,
    "Enumerate the sixteen labeled trees on four vertices and test all vertex orders as candidate paths.",
    towns(),
)
def tour(x):
    edges = {tuple(sorted(ints(s))) for s in x.splitlines()}
    return (
        "YES"
        if any(
            all(tuple(sorted((i, j))) in edges for i, j in zip(a, a[1:]))
            for a in permutations(range(1, 5))
        )
        else "NO"
    )


@task(
    3931,
    "Join the three decimal digits in order before testing divisibility by four.",
    cases(*product((1, 4, 8), (1, 2, 7), (1, 2, 4, 8))),
)
def divide(x):
    return "YES" if int("".join(x.split())) % 4 == 0 else "NO"


@task(
    4001,
    "Test the whole word and the two equal halves with the central character removed.",
    cases(
        "aba",
        "abc",
        "aaa",
        "abababa",
        "aaaaa",
        "aabaa",
        "abbba",
        "aaabaaa",
        "abcba",
        "abacaba",
        "xyzyx",
        "abcdefg",
        "zzzzzzz",
        "aabbbaa",
        "baababaab",
    ),
)
def mirrored(x):
    s = x.strip()
    h = len(s) // 2
    assert len(s) % 2 == 1
    return "Yes" if all(t == t[::-1] for t in (s, s[:h], s[h + 1 :])) else "No"
