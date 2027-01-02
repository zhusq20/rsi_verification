"""Supplementary cases from heights to restaurant ordering."""

from itertools import combinations, product
from math import prod, isqrt
from . import arrays, cases, draw, ints, lines, task


def heights():
    rng = draw(705)
    for _ in range(10):
        yield lines(*rng.sample(range(10001), 10))
    for a in ([0] * 10, [10000, 10000, 7, 9, 9, 8, 5, 8, 0, 0], range(10)):
        yield lines(*a)


@task(
    705,
    "Remove one maximum at a time. Equal-height peaks are distinct mountains.",
    heights(),
)
def highest(x):
    h = ints(x)
    assert len(h) == 10
    result = []
    for _ in range(3):
        result.append(max(h))
        h.remove(result[-1])
    return lines(*result)


@task(
    706,
    "All eight legal weather strings occur in the old suite. Check the complete legal domain separately. Exclude five old generated strings that contain other letters.",
    cases(*["".join(a) for a in product("RS", repeat=3)]),
)
def rain(x):
    s = x.strip()
    assert len(s) == 3 and set(s) <= set("RS")
    return max(map(len, s.split("S")))


@task(
    745,
    "Evaluate the exact difference of the floors at each integer from zero to the bound.",
    cases(
        *[
            (a, b, n)
            for a, b in [(7, 1), (7, 2), (3, 11), (100, 13), (1, 2), (13, 7)]
            for n in (1, b, 29)
        ]
    ),
)
def gap(x):
    a, b, n = ints(x)
    if n > 50000:
        raise NotImplementedError
    return max(a * v // b - a * (v // b) for v in range(n + 1))


@task(
    746,
    "Try integers in increasing order and test each possible divisor through the square root.",
    cases(
        2,
        3,
        4,
        7,
        8,
        9,
        11,
        15,
        17,
        24,
        25,
        27,
        29,
        37,
        49,
        51,
        79,
        90,
        100,
        121,
        123,
        998,
        9998,
        100000,
    ),
)
def first_prime(x):
    n = int(x)
    while any(n % d == 0 for d in range(2, isqrt(n) + 1)):
        n += 1
    return n


def witnesses():
    rng = draw(753)
    for n in range(1, 8):
        for _ in range(2):
            g = [n]
            for i in range(n):
                others = [
                    (j + 1, rng.randrange(2))
                    for j in range(n)
                    if i != j and rng.randrange(4)
                ]
                g.extend([len(others), *others])
            yield lines(*g)


@task(
    753,
    "Try every subset as honest. Only the testimony of members of that subset constrains an assignment.",
    witnesses(),
)
def honest(x):
    n, *data = ints(x)
    seq = iter(data)
    claims = [[(next(seq) - 1, next(seq)) for _ in range(next(seq))] for i in range(n)]
    return max(
        sum(s)
        for s in product((0, 1), repeat=n)
        if all(not s[i] or all(s[j] == v for j, v in g) for i, g in enumerate(claims))
    )


@task(
    756,
    "Use the complete integer product before comparing with the cutoff. Check zeros after large factors.",
    arrays(
        [
            (1, 1),
            (0, 0),
            (5, 3, 2),
            (1, 10**18),
            (10**18, 2),
            (2, 10**18, 0),
            (0, 10**18, 10**18),
            (10**9, 10**9),
            (10**9, 10**9 + 1),
            (10**8, 10**10 - 1),
            (99991, 99991, 99991),
            (10,) * 18,
            (10,) * 19,
            (1,) * 10,
        ]
    ),
)
def capped(x):
    n, *a = ints(x)
    if n > 100:
        raise NotImplementedError
    p = prod(a)
    return p if p <= 10**18 else -1


def perms():
    rng = draw(782)
    for n in (2, 3, 4, 7, 9):
        a = list(range(1, n + 1))
        yield a
        yield a[::-1]
        yield rng.sample(a, n)
        yield [n] + a[1:-1] + [1]


@task(
    782, "Try leaving the permutation unchanged and every single swap.", arrays(perms())
)
def swap(x):
    n, *a = ints(x)
    check = list(range(1, n + 1))
    assert sorted(a) == check
    if a == check:
        return "YES"
    for i, j in combinations(range(n), 2):
        b = a[:]
        b[i], b[j] = b[j], b[i]
        if b == check:
            return "YES"
    return "NO"


@task(
    785,
    "Test every positive price below 1010, where ten percent would first be too large.",
    cases(
        (1, 1),
        (1, 2),
        (1, 3),
        (2, 3),
        (2, 4),
        (3, 5),
        (5, 6),
        (7, 8),
        (8, 8),
        (8, 10),
        (20, 25),
        (37, 46),
        (72, 90),
        (79, 100),
        (80, 100),
        (99, 100),
        (100, 100),
    ),
)
def taxes(x):
    a, b = ints(x)
    return next((n for n in range(1, 1010) if 8 * n // 100 == a and n // 10 == b), -1)


@task(
    853,
    "Compare each square with the corresponding rotated square on a two-by-three board.",
    [
        lines(a, b)
        for a in ("aaa", "abb", "abz", "xyz", "rrp", "uou", "bcz")
        for b in (a, a[::-1], "aby")
    ],
)
def rotate(x):
    rows = x.split()
    return (
        "YES"
        if all(rows[i][j] == rows[1 - i][2 - j] for i, j in product(range(2), range(3)))
        else "NO"
    )


@task(
    860,
    "Try all allocations of the three unopened packs to two students.",
    cases(
        (1, 1, 1),
        (1, 1, 2),
        (2, 1, 1),
        (2, 3, 1),
        (3, 3, 3),
        (10, 5, 5),
        (3, 4, 5),
        (8, 2, 10),
        (99, 1, 100),
        (99, 2, 95),
        (100, 100, 100),
        (2, 7, 7),
        (8, 9, 17),
    ),
)
def candies(x):
    a = ints(x)
    ok = any(
        sum(k * v for k, v in zip(side, a)) == 0 for side in product((-1, 1), repeat=3)
    )
    return "Yes" if ok else "No"


def boxes():
    rng = draw(873)
    for m in (2, 3, 6, 11, 13, 10**9):
        for a in ([1] * 5, [m] * 3, [rng.randint(1, 20) for _ in range(7)]):
            yield lines((len(a), m), a)


@task(
    873, "Try every interval of boxes and directly check exact divisibility.", boxes()
)
def divisible(x):
    n, m, *a = ints(x)
    if n > 200:
        raise NotImplementedError
    return sum(sum(a[i:j]) % m == 0 for i in range(n) for j in range(i + 1, n + 1))


def dining():
    rng = draw(889)
    for n in range(1, 16):
        places = [
            (rng.choice(["a", "aa", "an", "x", "w"]), v)
            for v in rng.sample(range(101), n)
        ]
        yield lines(n, *places)


@task(
    889,
    "Read each city in lexical order and list its distinct scores from highest to lowest.",
    dining(),
)
def restaurants(x):
    n, *rows = x.splitlines()
    cities = {}
    for i, r in enumerate(rows, 1):
        k, v = r.split()
        cities.setdefault(k, []).append((int(v), i))
    return lines(
        *(j for k in sorted(cities) for _, j in sorted(cities[k], reverse=True))
    )
