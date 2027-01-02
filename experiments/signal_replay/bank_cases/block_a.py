"""Independent small instances for archive questions 11–327."""

from math import lcm
from . import cases, task, lines, ints, draw


@task(
    11,
    "Group adjacent integers into pairs and use the odd integers for the tight bound.",
    cases(
        *[
            (n, k)
            for n in (1, 2, 3, 6, 11, 37, 98, 99, 100)
            for k in ((n + 1) // 2, (n + 1) // 2 + 1)
        ]
    ),
)
def spaced(x):
    n, k = ints(x)
    return "YES" if 2 * k - 1 <= n else "NO"


@task(
    41,
    "Compare the hundreds digit with the units digit.",
    cases(
        100, 101, 107, 111, 121, 211, 234, 242, 404, 491, 505, 876, 899, 909, 923, 999
    ),
)
def palindrome(x):
    n = int(x)
    return "Yes" if n // 100 == n % 10 else "No"


def ranges():
    rng = draw(116)
    for k in (1, 2, 3, 5, 7, 12, 10**9):
        for a in ([1] * 6, [rng.randint(1, 16) for _ in range(9)]):
            yield lines((len(a), k), a)
    for a in [1, 2, 3]:
        yield lines((1, 2), a)


@task(
    116,
    "Take every nonempty contiguous slice and compare the literal remainder with its length.",
    ranges(),
)
def remainder(x):
    n, k, *a = ints(x)
    if n > 400:
        raise NotImplementedError
    return sum(sum(a[i:j]) % k == j - i for i in range(n) for j in range(i + 1, n + 1))


def edits():
    rng = draw(117)
    for length in range(1, 15):
        steps = [
            rng.choice(["1", "2 1 s", "2 2 c", "2 1 q", "1"]) for _ in range(length)
        ]
        yield lines("abz" if length % 2 else "q", len(steps), *steps)


@task(
    117, "Apply each entire reversal or one-character insertion to a string.", edits()
)
def edit(x):
    s, n, *ops = x.splitlines()
    assert int(n) == len(ops)
    for q in ops:
        if q == "1":
            s = s[::-1]
        else:
            _, f, c = q.split()
            s = c + s if f == "1" else s + c
    return s


@task(
    186,
    "Keep an ordered trace up to the first repeated term.",
    cases(
        1,
        2,
        3,
        4,
        5,
        8,
        10,
        11,
        16,
        19,
        23,
        27,
        31,
        64,
        72,
        73,
        95,
        96,
        97,
        98,
        99,
        100,
    ),
)
def repeat_index(x):
    v = int(x)
    history = []
    while v not in history:
        history.append(v)
        v = v // 2 if v % 2 == 0 else 3 * v + 1
    return len(history) + 1


def stones():
    rng = draw(228)
    for n in (2, 3, 4, 6, 8, 10, 12):
        a = sorted(rng.sample(range(1, 70), n))
        for c in (1, 300):
            yield lines((n, c), a)
    yield lines((3, 10**12), (1, 2, 10**6))


@task(
    228,
    "Find shortest paths by considering every possible predecessor in height order.",
    stones(),
)
def frog(x):
    n, c, *h = ints(x)
    if n > 1000:
        raise NotImplementedError
    assert n == len(h) and sorted(set(h)) == h
    dp = [0]
    for v in h[1:]:
        dp.append(min(cost + (v - h[i]) ** 2 + c for i, cost in enumerate(dp)))
    return dp[-1]


@task(
    294,
    "Enumerate the short intervals and check by inclusion and exclusion at their endpoints.",
    cases(
        (1, 1, 1, 2),
        (7, 7, 2, 4),
        (8, 8, 2, 3),
        (1, 14, 1, 6),
        (2, 13, 4, 8),
        (3, 108, 5, 5),
        (7, 44, 2, 9),
        (100, 131, 6, 9),
        (19, 43, 81, 83),
        (2, 42, 15, 25),
        (10**18 - 21, 10**18, 7, 12),
        (10**18 - 80, 10**18, 10**9, 99),
    ),
)
def neither(x):
    a, b, c, d = ints(x)

    def h(t):
        return t - t // c - t // d + t // lcm(c, d)

    z = h(b) - h(a - 1)
    if b - a < 200:
        assert z == sum(bool(i % c and i % d) for i in range(a, b + 1))
    return z


def courses():
    rng = draw(327)
    for n in (2, 3, 4, 7, 12):
        a = list(range(1, n + 1))
        for order in (a, a[::-1], rng.sample(a, n)):
            yield lines(
                n, order, rng.sample(range(1, 48), n), rng.sample(range(5, 51), n - 1)
            )


@task(
    327,
    "Use the positions of two consecutive dish labels to decide each bonus.",
    courses(),
)
def meal(x):
    n, order, values, bonuses = x.splitlines()
    a = ints(order)
    return sum(ints(values)) + sum(
        v for i, v in enumerate(ints(bonuses), 1) if a.index(i + 1) == a.index(i) + 1
    )
