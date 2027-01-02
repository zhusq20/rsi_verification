"""Small training instances with no archived joint pass, part 2."""

from . import task, limit, lines, ints, draw, arrays, cases
from itertools import combinations, product


def snacks():
    for i in range(1, 5):
        a = "".join(map(str, range(i, 0, -1)))
        for height in range(2, 5):
            w = len(a) + 6
            yield lines([height, w, i], *["." * w] * (height - 1), a + "Sabcde")
        if i <= 3:
            yield lines([2, w + 1, i], "." * i + "#" + "." * 6, a + "#Sabcde")


@task(
    443,
    "Use straight unobstructed food sequences or separating walls. Verify with breadth-first search of six-cell body states.",
    snacks(),
)
def crawl(x):
    h, *g = x.splitlines()
    n, m, food = ints(h)
    limit(all(len(row) == m for row in g))
    at = {c: (i, j) for i, row in enumerate(g) for j, c in enumerate(row)}
    start = tuple(at[c] for c in "Sabcde")
    seen = {(start, 0)}
    todo = [(start, 0, 0)]
    for worm, k, cost in todo:
        if k == food:
            return cost
        i, j = worm[0]
        for a, b in ((i - 1, j), (i + 1, j), (i, j - 1), (i, j + 1)):
            if not (0 <= a < n and 0 <= b < m) or (a, b) in worm[:-1] or g[a][b] == "#":
                continue
            new = ((a, b),) + worm[:-1]
            nextk = k + (g[a][b] == str(k + 1))
            if (new, nextk) not in seen:
                seen.add((new, nextk))
                todo.append((new, nextk, cost + 1))
    return -1


def valid(s):
    return "000" not in s and "111" not in s


def binary_pairs():
    r = draw(455)
    for n in range(2, 10):
        words = ["".join(s) for s in product("01", repeat=n) if valid("".join(s))]
        for _ in range(2):
            yield lines(n, *r.sample(words, 2))


@task(
    455,
    "Breadth-first search on strings that have no run of three equal digits.",
    binary_pairs(),
)
def edits(x):
    n, a, b = x.split()
    limit(int(n) <= 15)
    seen = {a}
    todo = [(a, 0)]
    for s, d in todo:
        if s == b:
            return d
        for i, c in enumerate(s):
            new = s[:i] + str(1 - int(c)) + s[i + 1 :]
            if valid(new) and new not in seen:
                todo.append((new, d + 1))
                seen.add(new)
    raise ValueError(x)


def walls():
    r = draw(470)
    for n, m in product([1, 2, 4, 6], [1, 3, 5, 6]):
        row = ["".join(r.choices("#..", k=m)) for _ in range(n)]
        row[0] = "#" + row[0][1:]
        yield lines((n, m), *row)


@task(
    470,
    "Measure the Manhattan distance from each cell to the closest black starting cell.",
    walls(),
)
def spread(x):
    h, *rows = x.splitlines()
    n, m = ints(h)
    limit(all(len(r) == m for r in rows) and n * m <= 400)
    black = [(i, j) for i, j in product(range(n), range(m)) if rows[i][j] == "#"]
    return max(
        min(abs(i - a) + abs(j - b) for a, b in black)
        for i, j in product(range(n), range(m))
    )


def towns():
    r = draw(484)
    for i in range(15):
        n = 3 + i % 4
        yield [
            r.choice([-1, -1] + [j for j in range(1, n + 1) if j != k])
            for k in range(1, n + 1)
        ]


@task(
    484,
    "Enumerate all requests, counting edges in a spanning forest of each request graph.",
    arrays(towns()),
)
def roads(x):
    n, *a = ints(x)
    limit(n <= 15 and (n - 1) ** a.count(-1) < 100000)
    choices = [
        [j for j in range(n) if j != i] if v == -1 else [v - 1] for i, v in enumerate(a)
    ]
    ans = 0
    for b in product(*choices):
        classes = list(range(n))
        for j, v in enumerate(b):
            if classes[j] != classes[v]:
                ans += 1
                old = classes[v]
                classes = [classes[j] if a == old else a for a in classes]
    return ans % 1000000007


def path_rules():
    r = draw(495)
    for a in range(13):
        n = 3 + a % 7
        m = r.randint(1, n)
        yield lines(
            n,
            *[(r.randrange(1, i), i) for i in range(2, n + 1)],
            m,
            *r.sample(list(combinations(range(1, n + 1), 2)), m),
        )


@task(
    495,
    "Enumerate black edge subsets and reject connected requested endpoints after black edges are removed.",
    path_rules(),
)
def colors(x):
    (n,), *edges = map(ints, x.splitlines())
    limit(n < 14)
    good = 0
    for mask in range(1 << (n - 1)):
        labels = list(range(n + 1))
        for i, (a, b) in enumerate(edges[: n - 1]):
            if not mask >> i & 1:
                labels = [labels[a] if q == labels[b] else q for q in labels]
        good += all(labels[u] != labels[v] for u, v in edges[n:])
    return good


def moles():
    r = draw(501)
    for i in range(13):
        n = 1 + i % 8
        xs = sorted(r.sample(list(product(range(1, 10), range(1, 5))), n))
        yield lines((n, 1 + i % 2, 2, 8), *[(a, b, r.randint(1, 14)) for a, b in xs])


@task(
    501,
    "Enumerate ordered integer hand positions at event times, maximizing over reachable predecessor pairs.",
    moles(),
)
def points(x):
    h, *rows = map(ints, x.splitlines())
    n, v, left, r = h
    if n == 1:
        a, t, p = rows[0]
        return p if min(abs(left - a), abs(r - a)) <= v * t else 0
    limit(max(r, max(a for a, t, p in rows)) <= 12 and n <= 10)
    prev = 0
    dp = {(left, r): 0}
    for t in sorted({t for _, t, _ in rows}):
        scores = {a: p for a, b, p in rows if b == t}
        new = {}
        for a, b in combinations(range(1, 15), 2):
            bonus = scores.get(a, 0) + scores.get(b, 0)
            best = max(
                (
                    p
                    for (u, w), p in dp.items()
                    if max(abs(a - u), abs(b - w)) <= v * (t - prev)
                ),
                default=-1,
            )
            if best >= 0:
                new[a, b] = bonus + best
        prev = t
        dp = new
    return max(dp.values())


def menu():
    r = draw(515)
    for i in range(14):
        n = 3 + i % 8
        yield lines(
            (n, r.randint(1, n)),
            *[(r.randint(1, n), r.randint(1, 18)) for _ in range(n)],
        )


@task(
    515,
    "Try all subsets of the required size, counting distinct toppings explicitly.",
    menu(),
)
def sushi(x):
    h, *rows = map(ints, x.splitlines())
    n, k = h
    limit(n <= 18)
    return max(
        sum(b for a, b in group) + len({a for a, b in group}) ** 2
        for group in combinations(rows, k)
    )


@task(
    528,
    "Directly build all rows of absolute differences.",
    [lines(n, "".join(draw(528 + n).choices("123", k=n))) for n in range(2, 19)]
    + [lines(6, "131313")],
)
def triangle(x):
    n, s = x.split()
    limit(int(n) < 1000)
    v = list(map(int, s))
    while len(v) > 1:
        v = [abs(a - b) for a, b in zip(v, v[1:])]
    return v[0]


@task(
    563,
    "At the smallest possible common tick, each new interval must divide the largest preset interval.",
    [lines(i, *draw(563 + i).choices(range(1, 22), k=i)) for i in range(1, 16)],
)
def unison(x):
    n, *t = ints(x)
    m = max(t)
    limit(n * m <= 100000)
    return sum(next(i - v for i in range(v, m + 1) if m % i == 0) for v in t)


@task(
    564,
    "Count required turns for every possible leader.",
    [lines(n, "".join(draw(n + 564).choices("WE", k=n))) for n in range(2, 18)],
)
def face(x):
    n, s = x.split()
    limit(len(s) < 500)
    return min(s[:i].count("W") + s[i + 1 :].count("E") for i in range(len(s)))


def travels():
    r = draw(592)
    for i in range(14):
        n = 3 + 2 * (i % 5)
        leaves = [1]
        edges = []
        for k in range(2, n, 2):
            a = leaves.pop(r.randrange(len(leaves)))
            for b in (k, k + 1):
                edges.append([a, r.randrange(10)])
                leaves.append(b)
        yield lines(n, *edges)


@task(
    592,
    "Try both child orders at every branch. For each leaf tour minimize the largest internal daily toll.",
    travels(),
)
def tours(x):
    (n,), *edges = map(ints, x.splitlines())
    limit(n <= 21)
    graph = [[] for i in range(n + 1)]
    for i, (a, v) in enumerate(edges, 2):
        graph[a].append((i, v))

    def visits(u):
        if not graph[u]:
            return [(0, 0, 0)]
        (a, x), (b, y) = graph[u]
        choices = []
        for (i, j, c), (p, q, d) in product(visits(a), visits(b)):
            for first, end, cross in (
                (i + x, q + y, j + x + p + y),
                (p + y, j + x, q + y + i + x),
            ):
                choices.append((first, end, max(c, d, cross)))
        return choices

    return min(z for a, b, z in visits(1))


@task(
    595,
    "Each exchange consumes the difference in empty and full bottle counts.",
    cases(
        *[(a, b, t) for a, b in [(1, 0), (5, 2), (5, 4), (6, 1)] for t in [0, 4, 6, 27]]
    ),
)
def empty(x):
    a, b, n = ints(x)
    return (n + b * (0 if n < a else 1 + (n - a) // (a - b))) % 1000000007


def apple_cases():
    r = draw(618)
    for j in range(13):
        n = 3 + j % 7
        a = r.sample(range(1, 26), n)
        if a == sorted(a, reverse=True):
            a.reverse()
        yield lines([n, j + 2], a)
    yield lines([6, 5], [9, 11, 6, 8, 2, 4])


@task(
    618,
    "Count pairs attaining the largest forward spread. Distinct prices make all such endpoints disjoint.",
    apple_cases(),
)
def apples(x):
    n, t, *a = ints(x)
    limit(n < 500)
    gain = [b - c for c, b in combinations(a, 2)]
    return gain.count(max(gain))
