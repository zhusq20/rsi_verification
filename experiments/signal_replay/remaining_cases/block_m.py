"""Finite enumerations and short input checks for training tasks."""

from functools import lru_cache
from itertools import combinations, product
from . import task, limit, lines, ints, draw, cases


def permutations():
    r = draw(3033)
    for n in range(2, 8):
        for k in sorted({1, n // 2, n - 1}):
            yield lines((n, k), r.sample(range(1, n + 1), n))


@task(
    3033,
    "Flood fill permutations using only the permitted pair exchanges, then take the minimum.",
    permutations(),
)
def exchanges(x):
    n, k, *a = ints(x)
    limit(n <= 8)
    todo = [tuple(a)]
    seen = set(todo)
    while todo:
        p = todo.pop()
        for i in range(n - k):
            for j in range(i + k, n):
                if abs(p[i] - p[j]) == 1:
                    q = list(p)
                    q[i], q[j] = q[j], q[i]
                    q = tuple(q)
                    if q not in seen:
                        seen.add(q)
                        todo.append(q)
    return list(min(seen))


@task(
    3100,
    "Enumerate all wrapped translates as masks. Cover the first remaining cell exactly once at each recursion.",
    cases(
        *[
            (1, 1, 1, 2, 3, 2),
            (1, 1, 2, 2, 2, 3),
            (1, 2, 1, 3, 4, 2),
            (2, 2, 2, 3, 3, 3),
            (2, 1, 1, 6, 3, 2),
            (1, 2, 2, 2, 4, 4),
            (2, 2, 1, 4, 4, 3),
            (2, 1, 2, 4, 2, 4),
            (3, 1, 2, 6, 2, 4),
            (1, 1, 3, 2, 2, 6),
            (2, 2, 1, 4, 5, 2),
            (1, 3, 1, 2, 6, 3),
            (2, 2, 2, 4, 4, 6),
            (3, 3, 1, 6, 6, 2),
        ]
    ),
)
def tiling(x):
    a, b, c, A, B, C = ints(x)
    n = A * B * C
    limit(n <= 96)
    of = [[] for _ in range(n)]
    for i, j, k in product(range(A), range(B), range(C)):
        cells = [
            ((i + di) % A * B + (j + dj) % B) * C + (k + dk) % C
            for di, dj, dk in product(range(a), range(b), range(c))
        ]
        mask = sum(1 << u for u in cells)
        for u in cells:
            of[u].append(mask)

    @lru_cache(None)
    def count(s):
        if not s:
            return 1
        u = (s & -s).bit_length() - 1
        return sum(count(s ^ m) for m in of[u] if m & s == m)

    return count((1 << n) - 1) % 1000000007


def tree_queries():
    r = draw(3107)
    for n in range(3, 18):
        t = [
            (r.randrange(1, v), v, r.choice([1, 2, 3, 19, 49, 10000]))
            for v in range(2, n + 1)
        ]
        q = r.sample(
            list(combinations(range(1, n + 1), 3)), min(n * (n - 1) * (n - 2) // 6, 9)
        )
        yield lines((n, len(q)), *t, *q)


@task(
    3107,
    "All-pairs distances followed by enumeration of every possible meeting vertex.",
    tree_queries(),
)
def meeting(x):
    n, q, *a = ints(x)
    limit(n <= 80)
    d = [[0 if i == j else 10**12 for i in range(n)] for j in range(n)]
    for m in range(0, 3 * n - 3, 3):
        i, j, w = a[m : m + 3]
        d[i - 1][j - 1] = d[j - 1][i - 1] = w
    for h in range(n):
        for r in d:
            for j in range(n):
                r[j] = min(r[j], r[h] + d[h][j])
    return [
        min(max(r[k - 1] for k in a[m : m + 3]) for r in d)
        for m in range(3 * n - 3, len(a), 3)
    ]


def duplicated():
    r = draw(3119)
    for n in range(2, 10):
        for v in [1, n]:
            yield lines(n, r.sample(list(range(1, n + 1)) + [v], n + 1))


@task(
    3119, "Count unique tuples formed by all subsequences of each length.", duplicated()
)
def subs(x):
    n, *a = ints(x)
    limit(n <= 15)
    return [len(set(combinations(a, i))) for i in range(1, n + 2)]


def coin_inputs():
    # On the 10-spaced 4x4 lattice nonzero line distances >= 10/sqrt(18) > 2.35.
    r = draw(3145)
    grid = list(product(range(0, 40, 10), repeat=2))
    for n in range(1, 9):
        for _ in range(2):
            starts = r.sample(grid, n)
            yield lines(
                n, *[(1, *p, *r.choice([q for q in grid if p != q])) for p in starts]
            )


@task(
    3145,
    "Search every reachable set of moved coins. Compare exact squared distances between centers and each motion segment.",
    coin_inputs(),
)
def coin_paths(x):
    n, *a = ints(x)
    coins = [a[i : i + 5] for i in range(0, len(a), 5)]

    def hits(coin, other, moved):
        r, s, t, u, v = coin
        R, w, y, z, h = other
        dx, dy = u - s, v - t
        X, Y = (z - s, h - t) if moved else (w - s, y - t)
        scale = dx**2 + dy**2
        dot = min(scale, max(0, X * dx + Y * dy))
        return (X * scale - dot * dx) ** 2 + (Y * scale - dot * dy) ** 2 <= (
            (r + R) * scale
        ) ** 2

    @lru_cache(None)
    def solve(s):
        return max(
            [0]
            + [
                1 + solve(s | 1 << i)
                for i, c in enumerate(coins)
                if not s >> i & 1
                and all(
                    not hits(c, p, s >> j & 1) for j, p in enumerate(coins) if j != i
                )
            ]
        )

    return solve(0)


def aircraft():
    r = draw(3181)
    for n in range(1, 15):
        yield lines(
            n,
            *[
                (*p, r.choice("UDLR"))
                for p in r.sample(list(product(range(5), repeat=2)), n)
            ],
        )
    yield lines(2, (1, 1, "U"), (1, 8, "D"))
    yield lines(2, (0, 2, "R"), (2, 0, "U"))


@task(
    3181,
    "Solve the two coordinate equalities for each aircraft pair in tenths of a unit of distance.",
    aircraft(),
)
def collision(x):
    v = {"U": (0, 1), "R": (1, 0), "D": (0, -1), "L": (-1, 0)}
    n, *b = x.split()
    craft = [
        (int(b[i]) * 10, int(b[i + 1]) * 10, *v[b[i + 2]]) for i in range(0, len(b), 3)
    ]
    ts = []
    for (x, y, u, w), (a, c, d, e) in combinations(craft, 2):
        if (u, w) == (d, e):
            continue
        t = (a - x) // (u - d) if u != d else (c - y) // (w - e)
        if t > 0 and x + t * u == a + t * d and y + t * w == c + t * e:
            ts.append(t)
    return min(ts, default="SAFE")


@task(
    3204,
    "Enumerate all values after each possible sequence of additions and doublings.",
    [lines(n, k) for n, k in product([1, 3, 5, 9], [1, 2, 5, 10])],
)
def board(x):
    n, k = ints(x)
    vals = {1}
    for _ in range(n):
        vals = {z for y in vals for z in (y * 2, y + k)}
    return min(vals)


@task(
    3220,
    "Try all possible overlap counts and retain feasible two-by-two tables.",
    cases(
        *[
            (1, 0, 1),
            (1, 1, 1),
            (2, 0, 0),
            (2, 1, 1),
            (7, 3, 4),
            (7, 4, 5),
            (9, 6, 6),
            (10, 0, 0),
            (10, 10, 0),
            (19, 5, 19),
            (100, 99, 1),
            (100, 99, 3),
            (100, 75, 88),
            (100, 1, 2),
        ]
    ),
)
def surveys(x):
    n, a, b = ints(x)
    f = [i for i in range(n + 1) if min(a - i, b - i, n - a - b + i) >= 0]
    return [max(f), min(f)]
