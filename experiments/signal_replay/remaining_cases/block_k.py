"""Recover small deterministic answers from problem rules, part 11."""

from itertools import permutations, product
from . import task, limit, lines, ints, draw


def game_scores():
    r = draw(2443)
    for i in range(14):
        points = sorted(r.sample(range(1, 33), 8), reverse=True)
        fact = r.sample(list(enumerate(points, 1)), i % 6 + 1)
        yield lines(len(fact), *fact)


@task(
    2443,
    "Fill the tail down to zero as specified by the official nonnegative-score statement at https://atcoder.jp/contests/tenka1-2017-beginner/tasks/tenka1_2017_b?lang=en",
    game_scores(),
)
def ranking(x):
    (n,), *a = map(ints, x.splitlines())
    k, v = max(a)
    return k + v


def ladder():
    r = draw(2479)
    for i in range(14):
        h = i % 6 + 2
        w = 2 * (i % 4 + 2)
        places = [
            (a, b) for a in range(1, h + 1) for b in range(1, w) if a % 2 == b % 2
        ]
        n = r.randint(1, len(places))
        yield lines([h, w, n], *r.sample(places, n))


@task(
    2479,
    "Permute the labels row by row, omitting erased bars, then invert the final ordering.",
    ladder(),
)
def bars(x):
    (h, w, n), *rows = map(ints, x.splitlines())
    limit(h * w <= 100000 and w <= 500)
    erased = set(map(tuple, rows))
    a = list(range(w + 1))
    for i in range(1, h + 1):
        for j in range(1, w):
            if (i - j) % 2 == 0 and (i, j) not in erased:
                a[j], a[j + 1] = a[j + 1], a[j]
    return [a.index(i) for i in range(1, w + 1)]


@task(
    2487,
    "Parse full decimal integers and compare them without floating-point conversion.",
    [lines(a, a + d) for a in (11, 99, 10**18, 10**30, 10**99) for d in (-1, 0, 1)],
)
def compare(x):
    a, b = ints(x)
    return "GREATER" if a > b else "LESS" if a < b else "EQUAL"


def permutation_trees():
    r = draw(2492)
    for i in range(14):
        n = 3 + i % 4
        yield lines(n, *[(j, r.randrange(1, j)) for j in range(2, n + 1)])
    yield lines(7, (1, 2), (1, 3), (1, 4), (2, 5), (3, 6), (4, 7))


def canonical(n, links):
    g = [[] for _ in range(n)]
    for a, b in links:
        g[a].append(b)
        g[b].append(a)

    def form(i, prev):
        return tuple(sorted(form(v, i) for v in g[i] if v != prev))

    return min(form(i, -1) for i in range(n))


@task(
    2492,
    "Enumerate permutations in order, matching the canonical rooted-tree shape over all possible roots.",
    permutation_trees(),
)
def isomorphism(x):
    (n,), *edges = map(ints, x.splitlines())
    limit(n <= 7)
    goal = canonical(n, [(a - 1, b - 1) for a, b in edges])
    for p in permutations(range(1, n + 1)):
        links = [
            (i, max(j for j, u in enumerate(p) if u < v))
            for i, v in enumerate(p)
            if v > 1
        ]
        if canonical(n, links) == goal:
            return p
    return -1


def hex_cases():
    for d in range(1, 8):
        yield lines([0, 0, 0, d], 0, [2, 8])
        if d > 1:
            yield lines(
                [0, 0, 0, d],
                6,
                (0, 1),
                (1, 0),
                (1, -1),
                (0, -1),
                (-1, -1),
                (-1, 0),
                (2, 9),
            )


@task(
    2503,
    "Restrict to the zero column with an open upward path or all six neighbors blocked, as in the public examples.",
    hex_cases(),
)
def hexagons(x):
    (sx, sy, gx, gy), (n,), *v = map(ints, x.splitlines())
    limit(sx == sy == gx == 0 and gy > 0)
    if n == 0:
        return 0
    if set(map(tuple, v[:-1])) == {(0, 1), (1, 0), (1, -1), (0, -1), (-1, -1), (-1, 0)}:
        return -1
    raise NotImplementedError


def towers():
    r = draw(2635)
    for i in range(13):
        n = i % 4 + 3
        yield lines(n, *[(r.randint(0, j - 1), j) for j in range(1, n)])


@task(
    2635,
    "Enumerate ordered height classes with ties by using every consecutive label starting at zero.",
    towers(),
)
def heights(x):
    (n,), *pairs = map(ints, x.splitlines())
    limit(n <= 6)
    return sum(
        len(set(z)) == max(z) + 1 and all(z[a] > z[b] for a, b in pairs)
        for z in product(range(n), repeat=n)
    )


def cards():
    r = draw(2636)
    for i in range(16):
        n = 3 + i % 2
        m = i % 7 + 6
        boards = [r.sample(range(1, n * n + 1), n * n) for _ in range(2)]
        yield lines(
            (n, 1 + i % 3, 1 + i % 2, m),
            *[b[j : j + n] for b in boards for j in range(0, n * n, n)],
            *r.sample(range(1, 23), m),
        )


@task(
    2636,
    "Compare earliest turns with the required number of completed rows, columns or full diagonals.",
    cards(),
)
def bingo(x):
    n, u, v, m, *z = ints(x)
    a, b, c = z[: n * n], z[n * n : 2 * n * n], z[2 * n * n :]

    def win(board, number):
        cells = [board[j : j + n] for j in range(0, n * n, n)]
        lines = (
            cells
            + list(zip(*cells))
            + [[cells[i][i] for i in range(n)], [cells[i][n - 1 - i] for i in range(n)]]
        )
        time = {v: i for i, v in enumerate(c, 1)}
        days = sorted(max(time.get(a, m + 1) for a in row) for row in lines)
        return days[number - 1] if number <= len(days) else m + 1

    t = win(a, u)
    s = win(b, v)
    return "DRAW" if t == s else "NEKO" if s < t else "USAGI"


def edges():
    r = draw(2658)
    for i in range(16):
        n = 2 + i % 6
        m = r.randint(1, n * (n - 1))
        yield lines((n, m), *r.sample(list(permutations(range(1, n + 1), 2)), m))


@task(
    2658,
    "Calculate transitive closure before and after each reversal. Count distinct sets of mutually reachable vertices.",
    edges(),
)
def strongly(x):
    (n, m), *links = map(ints, x.splitlines())
    limit(n <= 16)

    def count(flip):
        a = [{i} for i in range(n + 1)]
        for j, (u, v) in enumerate(links):
            if j == flip:
                u, v = v, u
            a[u].add(v)
        for k in range(1, n + 1):
            for t in a:
                if k in t:
                    t.update(a[k])
        return len({frozenset(j for j in a[i] if i in a[j]) for i in range(1, n + 1)})

    initial = count(-1)
    return ["diff" if count(i) != initial else "same" for i in range(m)]
