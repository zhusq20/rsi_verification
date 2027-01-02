"""Combinatorial reference checks, part 3."""

from itertools import product, combinations
from math import prod
from . import task, limit, lines, ints, cases, draw


def spells():
    r = draw(642)
    for i in range(14):
        k = 1 + i % 5
        yield lines(
            [r.randint(1, 40), k],
            *[(r.randint(1, 10), r.randint(1, 10)) for _ in range(k)],
        )


@task(
    642, "Compute the minimum cost to remove each amount of remaining health.", spells()
)
def damage(x):
    (h, n), *a = map(ints, x.splitlines())
    limit(h * n < 200000)
    d = [0]
    for i in range(1, h + 1):
        d.append(min(d[max(0, i - t)] + c for t, c in a))
    return d[-1]


@task(
    742,
    "Sort every possible window and count distinct full permutations.",
    [lines((i, 2 + i // 3), draw(742 + i).sample(range(i), i)) for i in range(2, 16)],
)
def sort_once(x):
    n, k, *a = ints(x)
    limit(n < 300)
    return len(
        {tuple(a[:i] + sorted(a[i : i + k]) + a[i + k :]) for i in range(n - k + 1)}
    )


@task(
    761,
    "Sum last digits of the indicated powers directly. The exponent layout is lost in the extracted text and checked against five examples.",
    cases(*[(a, m, k) for a in [0, 2, 3, 4, 7, 8, 9, 14] for m, k in [(0, 4), (2, 7)]]),
)
def digit(x):
    n, m, k = ints(x)
    limit(k <= 20000)
    return sum(pow(n, 1 + i * m, 10) for i in range(k))


@task(
    788,
    "Enumerate all subsequences with twice the requested half length.",
    [
        lines(i % 4 + 1, draw(788 + i).choices(range(1, 18), k=(i % 4 + 1) * 3))
        for i in range(14)
    ],
)
def subseq(x):
    n, *a = ints(x)
    limit(n <= 6)
    return max(sum(s[:n]) - sum(s[n:]) for s in combinations(a, 2 * n))


def dough():
    r = draw(790)
    for i in range(13):
        n = 2 + i % 4
        yield lines(
            [n, r.randint(3, 35), i % 4],
            r.randint(2, 9),
            *[(r.randint(1, 8), r.randint(1, j - 1)) for j in range(2, n + 1)],
        )


@task(
    790,
    "Enumerate the legal integer recipe counts in parent-before-child order under the remaining budget.",
    dough(),
)
def cakes(x):
    (n, t, d), (a,), *v = map(ints, x.splitlines())
    limit(n <= 6 and t <= 110 and d <= 12)

    def best(out, remaining):
        if len(out) == n:
            return sum(out)
        price, parent = v[len(out) - 1]
        low = out[parent - 1]
        return max(
            (
                best(out + [i], remaining - i * price)
                for i in range(low, min(remaining // price, low + d) + 1)
            ),
            default=-1,
        )

    return max(best([i], t - i * a) for i in range(t // a + 1))


def contest():
    r = draw(808)
    for i in range(14):
        n = i % 4 + 1
        a = [(r.randint(1, 5), 100 * r.randint(1, 8)) for _ in range(n)]
        m = sum(j * p * 100 + c for j, (p, c) in enumerate(a, 1))
        yield lines((n, r.randint(1, m // 100) * 100), *a)


@task(
    808,
    "Try every number solved at each score level and include bonuses only on completed levels.",
    contest(),
)
def bonus(x):
    (d, g), *a = map(ints, x.splitlines())
    limit(prod(p + 1 for p, c in a) <= 100000)
    return min(
        sum(s)
        for s in product(*(range(p + 1) for p, c in a))
        if sum(
            (i + 1) * 100 * v + (c if v == p else 0)
            for i, (v, (p, c)) in enumerate(zip(s, a))
        )
        >= g
    )


@task(
    867,
    "Try all choices of unchanged columns. Interpolate removed stretches monotonically to attain the positive-rise lower bound.",
    [
        lines([n, k], draw(867 + 10 * n + k).choices(range(9), k=n))
        for n in (2, 5, 8)
        for k in range(n + 1)
    ],
)
def paint(x):
    n, k, *a = ints(x)
    limit(n <= 16)

    def rises(s):
        return sum(max(0, b - a) for a, b in zip((0,) + s, s))

    return min(rises(t) for t in combinations(a, n - k))


@task(
    924,
    "Count occurrences of each manager in the list of direct reports.",
    [
        lines(n, [draw(n * 100 + i).randrange(1, i) for i in range(2, n + 1)])
        for n in range(2, 17)
    ],
)
def bosses(x):
    n, *a = ints(x)
    limit(n < 1000)
    return [a.count(i) for i in range(1, n + 1)]


@task(
    930,
    "Average over each possible next die roll recursively, including the continuation probability below target.",
    cases(
        *[
            (n, k, a)
            for n in (1, 3, 5, 8)
            for k, a in [(1, 10), (4, 50), (7, 99), (9, 25)]
        ]
    ),
)
def game(x):
    n, k, a = ints(x)
    limit(n * k <= 50000)
    mod = 998244353
    keep = a * pow(100, -1, mod) % mod
    dp = [0]
    for j in range(1, k + 1):
        dp.append(
            sum(1 if i >= j else dp[j - i] * keep for i in range(1, n + 1))
            * pow(n, -1, mod)
            % mod
        )
    return dp[-1]


def puzzles():
    r = draw(944)
    for i in range(16):
        n = 2 + i % 5
        m = 2 + i % 4
        a = r.choices(".#.", k=n * m)
        a[0] = a[-1] = "."
        yield lines([n, m], *["".join(a[j : j + m]) for j in range(0, len(a), m)])


@task(
    944,
    "Subtract the shortest path size from open cells. The missing game rules are in https://atcoder.jp/contests/abc088/tasks/abc088_d?lang=en",
    puzzles(),
)
def repaint(x):
    h, *g = x.splitlines()
    n, m = ints(h)
    limit(len(g) == n and all(len(r) == m for r in g))
    seen = {(0, 0)}
    todo = [(0, 0, 1)]
    for i, j, d in todo:
        if (i, j) == (n - 1, m - 1):
            return sum(t.count(".") for t in g) - d
        for a, b in ((i - 1, j), (i + 1, j), (i, j - 1), (i, j + 1)):
            if 0 <= a < n and 0 <= b < m and (a, b) not in seen and g[a][b] == ".":
                seen.add((a, b))
                todo.append((a, b, d + 1))
    return -1


def swap_trees():
    r = draw(949)
    for i in range(17):
        n = 3 + i % 5
        edges = []
        for _ in range(2):
            order = r.sample(range(1, n + 1), n)
            edges.extend([(order[j], r.choice(order[:j])) for j in range(1, n)])
        yield lines(n, *edges)


@task(
    949,
    "Search all orders of creating required red edges, removing any remaining blue edge on the path.",
    swap_trees(),
)
def red(x):
    from functools import lru_cache

    (n,), *edges = map(ints, x.splitlines())
    limit(n <= 8)
    graph = [[] for j in range(n + 1)]
    for i, (a, b) in enumerate(edges[: n - 1]):
        graph[a].append((b, 1 << i))
        graph[b].append((a, 1 << i))

    def path(a, b, prev):
        if a == b:
            return 0
        for t, e in graph[a]:
            if t == prev:
                continue
            suffix = path(t, b, a)
            if suffix is not None:
                return e | suffix

    paths = [path(u, v, 0) for u, v in edges[n - 1 :]]

    @lru_cache(None)
    def make(done, gone):
        if done == (1 << (n - 1)) - 1:
            return True
        for j, z in enumerate(paths):
            if (done >> j) & 1 or z & gone:
                continue
            for i in range(n - 1):
                if (z >> i) & 1 and make(done | 1 << j, gone | 1 << i):
                    return True
        return False

    return "YES" if make(0, 0) else "NO"


def tiles():
    r = draw(1004)
    for i in range(15):
        n = 2 + i % 6
        m = r.randint(1, n)
        body = ["".join(r.choices(".#", k=n)) for _ in range(n)]
        tile = (
            [line[:m] for line in body[-m:]]
            if i % 3 == 0
            else ["".join(r.choices(".#", k=m)) for _ in range(m)]
        )
        yield lines([n, m], *body, *tile)


@task(1004, "Test each translated position of the template literally.", tiles())
def match(x):
    h, *g = x.splitlines()
    n, m = ints(h)
    a, b = g[:n], g[n:]
    limit(len(b) == m and all(len(s) == n for s in a) and all(len(s) == m for s in b))
    return (
        "Yes"
        if any(
            [r[j : j + m] for r in a[i : i + m]] == b
            for i, j in product(range(n - m + 1), repeat=2)
        )
        else "No"
    )
