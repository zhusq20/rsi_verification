"""Small enumeration checks with boundary cases."""

from itertools import combinations, product
from . import task, limit, lines, ints, draw, cases, arrays


@task(
    3616,
    "Sum all pairwise Manhattan distances in each possible subset.",
    cases(
        *[
            (n, m, k)
            for n, m in [(1, 3), (2, 3), (4, 2), (3, 3), (4, 3)]
            for k in (2, (n * m + 1) // 2, n * m)
        ]
    ),
)
def pieces(x):
    n, m, k = ints(x)
    limit(n * m <= 16)
    cells = list(product(range(n), range(m)))
    return (
        sum(
            abs(i - u) + abs(j - v)
            for p in combinations(cells, k)
            for (i, j), (u, v) in combinations(p, 2)
        )
        % 1000000007
    )


def medians():
    r = draw(3622)
    for n in range(2, 34, 2):
        yield r.choices([1, 2, 3, 6, 7, 10**9], k=n)


@task(
    3622,
    "Delete each element, sort the remainder, and read its middle entry.",
    arrays(medians()),
)
def med(x):
    n, *a = ints(x)
    limit(n <= 500)
    return [sorted(a[:i] + a[i + 1 :])[n // 2 - 1] for i in range(n)]


def chess():
    r = draw(3693)
    for n in range(2, 6):
        for j in range(5):
            yield r.choices(range(1, min(n, 13 // n) + 1), k=n)
    yield [1]
    yield [4, 1, 4, 1]


@task(
    3693,
    "List the visible cells for each possible rook. Enumerate subsets and require complete coverage.",
    arrays(chess()),
)
def rook(x):
    n, *a = ints(x)
    limit(sum(a) <= 16)
    cells = [(i, j) for i, w in enumerate(a) for j in range(w)]
    attack = []
    for i, j in cells:
        attack.append(
            sum(
                1 << t
                for t, (u, v) in enumerate(cells)
                if i == u or (j == v and min(a[min(i, u) : max(i, u) + 1]) > j)
            )
        )
    covered = [0]
    for s in attack:
        covered += [c | s for c in covered]
    return covered.count((1 << len(cells)) - 1) % 998244353


def bdays():
    r = draw(3704)
    d = [
        (1, 1, 1),
        (100, 2, 28),
        (400, 2, 29),
        (1900, 3, 1),
        (1999, 12, 31),
        (2000, 2, 29),
        (2000, 3, 1),
        (2001, 2, 28),
        (2004, 2, 29),
        (3000, 12, 31),
    ]
    for a, b in [(5, 6), (2, 8), (1, 3), (6, 6), (9, 0), (7, 5)] + [
        tuple(r.sample(range(len(d)), 2)) for _ in range(11)
    ]:
        yield lines(d[a], d[b])


@task(
    3704,
    "Check the ages on both birthdays in a future leap year and a future common year, moving February 29 to March 1 when required.",
    bdays(),
)
def birthday(x):
    a, b, c, d, e, f = ints(x)
    ans = 0
    for y in (3200, 3201):

        def anniversary(m, z):
            return (3, 1) if y == 3201 and (m, z) == (2, 29) else (m, z)

        p, q = anniversary(b, c), anniversary(e, f)
        for t in (p, q):
            ans = max(ans, abs((y - a - (t < p)) - (y - d - (t < q))))
    return ans


def point_tests():
    r = draw(3735)
    for n in range(1, 14):
        k = r.randint(1, 13)
        qs = [(1, n)] + [sorted(r.choices(range(1, n + 1), k=2)) for i in range(5)]
        yield lines((n, k), sorted(r.sample(range(27), n)), len(qs), *qs)


@task(
    3735,
    "Enumerate subsets of each interval from largest to smallest and union all maximum packings.",
    point_tests(),
)
def points(x):
    n, k, *a = ints(x)
    limit(n <= 16)
    ans = []
    for left, r in zip(a[n + 1 :: 2], a[n + 2 :: 2]):
        for j in range(r - left + 1, 0, -1):
            sets = [
                s
                for s in combinations(a[left - 1 : r], j)
                if all(v - u >= k for u, v in zip(s, s[1:]))
            ]
            if sets:
                ans.append(len(set().union(*sets)))
                break
    return ans


def play():
    r = draw(3742)
    for j in range(15):
        n = 2 + j // 3
        edges = list(combinations(range(1, n + 1), 2))
        e = r.sample(edges, r.randint(1, min(9, len(edges))))
        yield lines((n, len(e)), *e)


@task(
    3742,
    "Enumerate each subgraph. Compute the game winner at each pair of positions in reverse topological order.",
    play(),
)
def winning(x):
    n, m, *a = ints(x)
    limit(m <= 12)
    total = 0
    for s in range(1 << m):
        g = [[] for i in range(n + 1)]
        for i in range(m):
            if s >> i & 1:
                g[a[i * 2]].append(a[i * 2 + 1])
        win = {}
        for i in range(n, 0, -1):
            for j in range(n, 0, -1):
                win[i, j] = any(not win[u, j] for u in g[i]) or any(
                    not win[i, v] for v in g[j]
                )
        total += win[1, 2]
    return total % 1000000007


def weapons():
    r = draw(3763)
    for j in range(15):
        n = 1 + j // 3
        data = [n]
        for _ in range(n):
            x, z = sorted(r.sample(range(0, 20, 4), 2))
            y, w = sorted(r.sample(range(0, 20, 4), 2))
            data.extend([4, (x, y), (z, y), (z, w), (x, w)])
        data.extend([8, *[r.choices(range(-1, 19, 2), k=4) for _ in range(8)]])
        yield lines(*data)


@task(
    3763,
    "Only axis-aligned rectangles. Compress open cells using every side, then find the cheapest sequence of edge crossings in the cell graph.",
    weapons(),
)
def polygons(x):
    a = iter(ints(x))
    rect = []
    for _ in range(next(a)):
        vertices = [(next(a), next(a)) for _ in range(next(a))]
        xx = sorted({v[0] for v in vertices})
        yy = sorted({v[1] for v in vertices})
        limit(len(xx) == len(yy) == 2 and len(vertices) == 4)
        rect.append((xx, yy))
    X = sorted({-2000, 2000} | {t for xx, yy in rect for t in xx})
    Y = sorted({-2000, 2000} | {t for xx, yy in rect for t in yy})
    c = {
        (i, j): sum(left <= x < r and b <= y < t for (left, r), (b, t) in rect)
        for i, x in enumerate(X[:-1])
        for j, y in enumerate(Y[:-1])
    }

    def cell(x, y):
        return sum(t <= x for t in X) - 1, sum(t <= y for t in Y) - 1

    def minimum(s, t):
        d = {s: 0}
        todo = [s]
        while todo:
            i, j = todo.pop()
            for v in ((i - 1, j), (i + 1, j), (i, j - 1), (i, j + 1)):
                if v not in c:
                    continue
                u = d[i, j] + abs(c[i, j] - c[v])
                if u < d.get(v, 10**9):
                    d[v] = u
                    todo.append(v)
        return d[t]

    return [
        minimum(cell(next(a), next(a)), cell(next(a), next(a))) for _ in range(next(a))
    ]


@task(
    3771,
    "Enumerate completions with at most four unknown letters and require strict ordering of adjacent words.",
    [
        lines(len(seq.split()), *seq.split())
        for seq in [
            "?",
            "? ?",
            "a ?",
            "? z",
            "a ? b",
            "a ? c",
            "?a ?b",
            "a ab ab?",
            "?? ?a",
            "a? aa?",
            "b? c? d?",
            "?? a",
            "? ??",
            "a?b a?d b",
            "aa a? b? zz",
            "a b c d",
        ]
    ],
)
def dictionary(x):
    n, *w = x.split()
    h = x.count("?")
    limit(h <= 4)
    total = 0
    for c in product("abcdefghijklmnopqrstuvwxyz", repeat=h):
        it = iter(c)
        a = [
            "".join(next(it) if t == "?" else t for t in z) if "?" in z else z
            for z in w
        ]
        total += all(u < v for u, v in zip(a, a[1:]))
    return total % 1000000007
