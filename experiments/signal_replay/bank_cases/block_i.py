"""Additional small cases for tasks 2956–3322."""

from itertools import combinations, permutations, product
from . import arrays, cases, draw, ints, lines, task


@task(
    2956,
    "Generate all products on the nine-by-nine table and test membership.",
    cases(
        1,
        3,
        5,
        8,
        9,
        11,
        12,
        15,
        17,
        19,
        24,
        29,
        37,
        42,
        47,
        49,
        63,
        64,
        72,
        80,
        81,
        82,
        99,
        100,
    ),
)
def table(x):
    return (
        "Yes" if int(x) in {a * b for a in range(1, 10) for b in range(1, 10)} else "No"
    )


def dictionary():
    rng = draw(2982)
    for n in range(1, 15):
        ops = ["find AA", "insert GT", "find GT"]
        ops.extend(
            (
                rng.choice(["find", "insert"]),
                rng.choice(["GT", "AG", "TG", "A", "C", "AA", "GAC"]),
            )
            for _ in range(n)
        )
        yield lines(len(ops), *ops)


@task(
    2982,
    "Use an initially empty set and answer queries as they occur. Include repeated insertions.",
    dictionary(),
)
def words(x):
    n, *ops = x.splitlines()
    result = []
    seen = set()
    for row in ops:
        op, word = row.split()
        if op == "find":
            result.append("yes" if word in seen else "no")
        else:
            seen.add(word)
    return lines(*result)


@task(
    2998,
    "Apply the inclusive threshold at 30 to positive and negative temperatures.",
    cases(-40, -10, -1, 0, 1, 12, 24, 25, 27, 28, 29, 30, 31, 32, 36, 37, 38, 39, 40),
)
def cooling(x):
    return "Yes" if int(x) >= 30 else "No"


def operations():
    rng = draw(3004)
    for n in range(2, 10):
        values = [rng.randint(1, n) for _ in range(n)]
        for ops in ("M" * (n - 1), "m" * (n - 1), "".join(rng.choices("Mm", k=n - 1))):
            yield lines(n, values, ops)


@task(
    3004,
    "For each operation build the entire next row from neighboring entries of the previous row.",
    operations(),
)
def compression(x):
    n, values, ops = x.splitlines()
    if int(n) > 500:
        raise NotImplementedError
    a = ints(values)
    for op in ops:
        f = max if op == "M" else min
        a = [f(i, j) for i, j in zip(a, a[1:])]
    return a[0]


@task(
    3027,
    "Try every order of the digits with the one-digit addend on the right. Commutativity covers both plus positions.",
    cases(*product((1, 2, 8), (1, 3), (2, 5, 9))),
)
def plus(x):
    return max(10 * i + j + k for i, j, k in permutations(ints(x)))


@task(
    3128,
    "List all divisors for each small integer. Check large inputs by grouping divisors with the same number of multiples.",
    cases(
        1,
        2,
        3,
        5,
        7,
        8,
        9,
        10,
        11,
        12,
        17,
        19,
        26,
        30,
        41,
        53,
        64,
        79,
        90,
        99,
        115,
        127,
    ),
)
def weighted(x):
    n = int(x)
    i = 1
    total = 0
    while i <= n:
        q = n // i
        j = n // q
        total += (i + j) * (j - i + 1) // 2 * (q * (q + 1) // 2)
        i = j + 1
    if n <= 1000:
        assert total == sum(
            v for v in range(1, n + 1) for d in range(1, v + 1) if v % d == 0
        )
    return total


@task(
    3187,
    "Collect the distinct paint numbers in a set.",
    cases(*product((2, 9, 100), (1, 2, 9), (1, 2, 100))),
)
def colors(x):
    return len(set(ints(x)))


def fruits():
    rng = draw(3240)
    for n in range(1, 10):
        values = [rng.randint(1, 30) for i in range(n)]
        for k in (1, n, max(1, n // 2)):
            yield lines((n, k), values)


@task(3240, "Try every subset of the required size and compare total prices.", fruits())
def shop(x):
    n, k, *a = ints(x)
    if n > 20:
        raise NotImplementedError
    return min(map(sum, combinations(a, k)))


def monsters():
    for actions in ([1], [2, 4], [2, 2, 2], [8, 7, 1, 9], [10000] * 8):
        for h in (1, sum(actions), sum(actions) + 1, 10**9):
            yield lines((h, len(actions)), actions)


@task(
    3246,
    "Apply the full list once. Damage is positive so skipping a move cannot improve the total.",
    monsters(),
)
def combat(x):
    h, n, *moves = ints(x)
    for d in moves:
        h -= d
    return "Yes" if h <= 0 else "No"


@task(
    3259,
    "Perform the two swaps in their specified order.",
    cases(*product((1, 2, 53), (1, 3), (2, 5, 98))),
)
def swap(x):
    a, b, c = ints(x)
    a, b = b, a
    a, c = c, a
    return a, b, c


def roads():
    rng = draw(3289)
    for n in range(2, 15):
        edges = [rng.sample(range(1, n + 1), 2) for _ in range(n)]
        yield lines((n, n + 1), *edges, edges[0])


@task(
    3289,
    "Count appearances of each city among endpoints, keeping parallel roads.",
    roads(),
)
def city(x):
    n, m, *a = ints(x)
    assert len(a) == 2 * m
    return lines(*(a.count(i) for i in range(1, n + 1)))


@task(
    3322,
    "Inspect each unordered pair for equality on small lists.",
    arrays(
        [
            [1, 1],
            [1, 2],
            [1, 4, 4],
            [5, 7, 6],
            [5, 8, 5],
            [9, 7, 10, 7],
            [10**9, 1, 2],
            [10**9, 1, 10**9],
            [3, 2, 1, 4],
            range(1, 15),
            range(17, 1, -1),
            [7] * 7,
        ]
    ),
)
def distinct(x):
    n, *a = ints(x)
    if n > 500:
        raise NotImplementedError
    return "YES" if all(i != j for i, j in combinations(a, 2)) else "NO"
