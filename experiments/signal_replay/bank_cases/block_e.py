"""Small instances for tasks 1225–1677."""

from itertools import combinations, product
from string import ascii_lowercase
from . import arrays, cases, draw, ints, lines, task


@task(
    1225,
    "Use the final digit to index the ten prescribed readings.",
    cases(*range(101, 121), 3, 20, 500, 999),
)
def reading(x):
    return "pon pon hon bon hon hon pon hon pon hon".split()[int(x) % 10]


@task(
    1240,
    "Add each unordered pair product as an integer before taking the remainder.",
    arrays(
        [
            (0, 0),
            (1, 0),
            (2, 2),
            (1, 9, 2, 4),
            (0, 1, 0, 7),
            (7, 1, 2, 2),
            (10**9, 3),
            (10**9,) * 4,
            (1,) * 12,
            (4, 3, 2, 1),
            range(11),
            (999999999, 1000000000, 100000000),
        ]
    ),
)
def products(x):
    n, *a = ints(x)
    if n > 500:
        raise NotImplementedError
    return sum(i * j for i, j in combinations(a, 2)) % (10**9 + 7)


@task(
    1320,
    "List all unordered pairs and retain those whose sum is odd.",
    cases(
        2,
        3,
        4,
        5,
        8,
        9,
        10,
        11,
        17,
        24,
        25,
        29,
        30,
        33,
        37,
        50,
        51,
        79,
        95,
        98,
        99,
        100,
    ),
)
def odd_pair(x):
    return sum((a + b) % 2 for a, b in combinations(range(1, int(x) + 1), 2))


@task(
    1347,
    "Complete the lowercase alphabet by checking membership in the five-letter vowel set.",
    cases(*ascii_lowercase),
)
def vowel(x):
    return "vowel" if x.strip() in "aeiou" else "consonant"


@task(
    1414,
    "Enumerate every feasible number of long jumps and complete the distance with unit jumps.",
    cases(
        (1, 2),
        (1, 10000),
        (2, 2),
        (2, 3),
        (3, 2),
        (4, 3),
        (17, 5),
        (17, 19),
        (24, 6),
        (24, 7),
        (25, 6),
        (100, 99),
        (10000, 2),
        (9999, 10000),
    ),
)
def jumps(x):
    d, k = ints(x)
    return min(large + d - large * k for large in range(1 + d // k))


def letters():
    rng = draw(1417)
    for _ in range(12):
        yield lines(*["".join(rng.choices(ascii_lowercase, k=3)) for _ in range(3)])


@task(
    1417, "Use the first, middle and last positions of the flattened grid.", letters()
)
def diagonal(x):
    s = "".join(x.split())
    assert len(s) == 9
    return s[0] + s[4] + s[8]


def strings():
    for s in [
        "DMC",
        "CMD",
        "DDD",
        "DDMC",
        "DMMC",
        "DMMCCC",
        "DOMAC",
        "MDCCAMDCA",
        "DMCNDMC",
        "DDMMMCCC",
        "AAAMM",
        "MDCDMDCDMC",
        "DMCDMC",
        "DCDMCCC",
    ]:
        q = list(range(3, len(s) + 1))
        yield lines(len(s), s, len(q), q)


@task(
    1433,
    "Try every ordered triple of positions and compare the outer distance with each query.",
    strings(),
)
def dmc(x):
    h, s, count, *queries = x.split()
    n = int(h)
    if n > 100:
        raise NotImplementedError
    widths = [
        c - a for a, b, c in combinations(range(n), 3) if s[a] + s[b] + s[c] == "DMC"
    ]
    return lines(*(sum(w < int(k) for w in widths) for k in queries))


@task(
    1601,
    "Enumerate all 16 four-sign strings and add four signed units.",
    cases(*["".join(a) for a in product("+-", repeat=4)]),
)
def signs(x):
    return sum({"+": 1, "-": -1}[v] for v in x.strip())


@task(
    1612,
    "Use the minimum height for every contiguous range.",
    arrays(
        [
            (0,),
            (1,),
            (1, 2),
            (3, 3),
            (4, 2, 2, 4),
            (1, 0, 1),
            (6, 2, 5, 4, 5, 1, 6),
            (1, 3, 3, 3, 1),
            (10**9,) * 6,
            (0, 3, 1, 4, 5, 1),
            range(7),
            range(6, -1, -1),
            (2, 3, 2, 3, 2),
        ]
    ),
)
def largest(x):
    n, *a = ints(x)
    if n > 200:
        raise NotImplementedError
    return max((j - i) * min(a[i:j]) for i in range(n) for j in range(i + 1, n + 1))


def balls():
    rng = draw(1623)
    for n in range(3, 15):
        yield [rng.randint(1, n - 1) for _ in range(n)]
    yield [1] * 4
    yield [2, 1, 3]


@task(
    1623,
    "Remove one ball in turn and count equal pairs in what remains.",
    arrays(balls()),
)
def equals(x):
    n, *a = ints(x)
    if n > 80:
        raise NotImplementedError
    return lines(
        *(sum(i == j for i, j in combinations(a[:k] + a[k + 1 :], 2)) for k in range(n))
    )


@task(
    1661,
    "Check that the set of three positive side lengths has size one.",
    cases(
        *[(n, n, m) for n in (1, 3, 8, 11, 34, 56, 100) for m in (n, 2)],
        (2, 3, 2),
        (1, 2, 2),
        (7, 8, 9),
    ),
)
def triangle(x):
    return "Yes" if len(set(ints(x))) == 1 else "No"


def rounds():
    rng = draw(1677)
    for n in range(1, 6):
        for m in (1, 5, 17):
            yield lines(n, *[rng.randint(1, m) for _ in range(2**n)])


@task(
    1677,
    "Reduce adjacent pairs each round. Equal values survive unchanged and unequal values produce the difference.",
    rounds(),
)
def hardness(x):
    n, *a = ints(x)
    assert len(a) == 2**n
    for _ in range(n):
        a = [u if u == v else abs(u - v) for u, v in zip(a[::2], a[1::2])]
    return a[0]
