"""Small direct simulations for non-archived problems, part 9."""

from itertools import combinations, product
from . import task, limit, lines, ints, draw


def neighborhoods():
    r = draw(1865)
    for j in range(13):
        n = 1 + j % 6
        yield lines(
            n,
            *[
                (a, b, r.randint(1, 10))
                for a, b in r.sample(list(product(range(-3, 4), repeat=2)), n)
            ],
        )


@task(
    1865,
    "Enumerate lines through residential coordinates. For any fixed assignment, a weighted median is optimal.",
    neighborhoods(),
)
def rail(x):
    (n,), *a = map(ints, x.splitlines())
    pool = sorted({(i, t[i]) for t in a for i in (0, 1) if t[i]})
    limit(len(pool) <= 14)

    def total(b):
        return sum(
            t[2] * min([abs(t[0]), abs(t[1])] + [abs(t[v] - w) for v, w in b])
            for t in a
        )

    return [
        min(total(b) for b in combinations(pool, min(k, len(pool))))
        for k in range(n + 1)
    ]


def shops():
    r = draw(1913)
    for i in range(15):
        yield lines(5, *[r.choices(range(1, 15), k=4) for _ in range(5)])


@task(
    1913,
    "Simulate morning stocks until service fails or a previous morning repeats.",
    shops(),
)
def juice(x):
    n, *a = x.splitlines()
    ans = []
    for line in a:
        p, b, c, d = ints(line)
        seen = set()
        while p >= b and p not in seen:
            limit(len(seen) <= 2000)
            seen.add(p)
            p -= b
            if p <= c:
                p += d
        ans.append("Yes" if p >= b else "No")
    return ans


def inks():
    r = draw(1941)
    for i in range(14):
        n = 2 + i % 2
        m = 2 + i % 3
        cells = ["S"] + r.choices("o.x", k=n * m - 2) + ["G"]
        yield lines([n, m], *["".join(cells[j : j + m]) for j in range(0, n * m, m)])


@task(
    1941,
    "Run shortest-path search on position and the full set of painted squares, with explicit three-cell shots.",
    inks(),
)
def ink(x):
    from heapq import heappop, heappush

    h, *g = x.splitlines()
    n, m = ints(h)
    s = "".join(g)
    limit(len(g) == n and all(len(t) == m for t in g) and len(s) - s.count("#") <= 15)
    todo = [(0, s.index("S"), sum(1 << i for i, c in enumerate(s) if c == "o"))]
    seen = set()
    while todo:
        d, u, mask = heappop(todo)
        if s[u] == "G":
            return d
        if (u, mask) in seen:
            continue
        seen.add((u, mask))
        for di, dj in ((0, 1), (1, 0), (-1, 0), (0, -1)):
            a, b = divmod(u, m)
            more = mask
            for step in range(3):
                a += di
                b += dj
                if not (0 <= a < n and 0 <= b < m) or g[a][b] == "#":
                    break
                v = a * m + b
                if not step and ((mask >> v) & 1 or s[v] != "x"):
                    heappush(todo, (d + 2 - ((mask >> v) & 1), v, mask))
                more |= 1 << v
            if more != mask:
                heappush(todo, (d + 2, u, more))
    raise ValueError(x)


def updates():
    r = draw(1982)
    for n in range(2, 16):
        a = [[] for _ in range(n)]
        for j in range(1, n):
            a[r.randrange(j)].append(j)
        events = [(1, 1), (0, n - 1, 20), (1, n - 1), (1, 1), (0, 1, 7), (1, n - 1)]
        yield lines(n, *[[len(s)] + s for s in a], len(events), *events)


@task(
    1982,
    "Store weights on child nodes and walk the parent links for all operations.",
    updates(),
)
def sums(x):
    (n,), *a = map(ints, x.splitlines())
    limit(n * len(a) <= 500000)
    p = [0] * n
    w = [0] * n
    out = []
    for i, row in enumerate(a[:n]):
        for j in row[1:]:
            p[j] = i
    for q, u, *v in a[n + 1 :]:
        total = 0
        while u:
            if q == 0:
                w[u] += v[0]
            else:
                total += w[u]
            u = p[u]
        if q:
            out.append(total)
    return out


def christmas():
    r = draw(2014)
    for i in range(16):
        n = i % 8 + 2
        yield lines(n, *[(j, r.randrange(1, j)) for j in range(2, n + 1)])


@task(
    2014,
    "Partition the edges into simple paths, minimizing path count and then maximum length.",
    christmas(),
)
def paths(x):
    from functools import lru_cache

    (n,), *edges = map(ints, x.splitlines())
    limit(n <= 14)
    graph = [[] for _ in range(n + 1)]
    for j, (a, b) in enumerate(edges):
        graph[a].append((b, 1 << j))
        graph[b].append((a, 1 << j))
    masks = set()
    for a in range(1, n + 1):
        todo = [(a, 0, 0)]
        for i, prev, mask in todo:
            if mask:
                masks.add(mask)
            todo.extend((j, i, mask | m) for j, m in graph[i] if j != prev)

    @lru_cache(None)
    def best(todo):
        if not todo:
            return 0, 0
        e = todo & -todo
        return min(
            (a + 1, max(b, m.bit_count()))
            for m in masks
            if m & e and m & todo == m
            for a, b in [best(todo ^ m)]
        )

    return best((1 << (n - 1)) - 1)


def pixels():
    r = draw(2096)
    for _ in range(12):
        yield lines(*["".join(r.choices("adB9*#230", k=8)) for j in range(8)])


@task(
    2096,
    "Rotate the eight-by-eight array by transposing reversed rows three times.",
    pixels(),
)
def rotate(x):
    g = x.splitlines()
    limit(len(g) == 8 and all(len(s) == 8 for s in g))
    out = []
    for name in [90, 180, 270]:
        g = ["".join(s) for s in zip(*g[::-1])]
        out += [name, *g]
    return out


@task(
    2105,
    "Take the earliest minimal reachable letter, subtracting its distance from the adjacent-swap budget.",
    [
        lines(s, t)
        for s in ("bca", "cababc", "zyxwvu", "cdadcba")
        for t in (0, 1, 3, 15)
    ],
)
def swap(x):
    s, t = x.split()
    b = int(t)
    out = ""
    limit(len(s) < 2000)
    while s:
        i = s.index(min(s[: b + 1]))
        out += s[i]
        b -= i
        s = s[:i] + s[i + 1 :]
    return out


def sheets():
    r = draw(2108)
    for j in range(12):
        a, b, c, d, e, f = r.sample("abCDEF679", 6)
        corners = [
            (a, b, c),
            (a, c, d),
            (a, d, e),
            (a, e, b),
            (f, c, b),
            (f, d, c),
            (f, e, d),
            (f, b, e),
        ]
        if j % 3 == 1:
            corners[-1] = (f, e, b)
        if j % 3 == 2:
            corners[1] = corners[0]
        r.shuffle(corners)
        yield lines(
            (3, 40),
            "".join("." + t[0] + "..." for t in corners),
            "".join("#" + t[1] + t[2] + "#." for t in corners),
            ".#..." * 8,
        )


@task(
    2108,
    "Use one six-square net layout. Match the cyclic color order at each corner to all assignments of six outer faces.",
    sheets(),
)
def cube(x):
    from itertools import permutations

    limit(len(x.splitlines()) == 4)
    (h, t, m, b) = x.splitlines()
    limit(
        ints(h) == [3, 40] and all(len(s) == 40 for s in [t, m, b]) and b == ".#..." * 8
    )

    def cyclic(u):
        return min(u, u[1:] + u[:1], u[2:] + u[:2])

    corners = []
    for i in range(0, 40, 5):
        limit(
            t[i] == m[i + 4] == "."
            and t[i + 2 : i + 5] == "..."
            and m[i] == m[i + 3] == "#"
        )
        corners.append(cyclic((t[i + 1], m[i + 1], m[i + 2])))
    if len(set(corners)) != 8:
        return "No"
    colors = sorted(set(t + m) - {".", "#"})
    if len(colors) != 6:
        return "No"
    for order in permutations(colors):
        groups = set()
        for v in product((0, 1), repeat=3):
            q = tuple(order[2 * i + u] for i, u in enumerate(v))
            groups.add(cyclic(q if sum(v) % 2 == 0 else q[::-1]))
        if set(corners) == groups:
            return "Yes"
    return "No"


@task(
    2117,
    "Enumerate successive window shuffles and average the terminal inversion counts.",
    [
        lines([n, k], draw(2117 + i).sample(range(1, n + 1), n))
        for i in range(15)
        for n in (3 + i % 4,)
        for k in [2 + (i % 2)]
    ],
)
def shuffle(x):
    from itertools import permutations
    from math import factorial

    n, k, *a = ints(x)
    limit(n <= 8 and factorial(k) ** (n - k + 1) < 40000)
    perms = [tuple(a)]
    for i in range(n - k + 1):
        perms = [
            t[:i] + part + t[i + k :]
            for t in perms
            for part in permutations(t[i : i + k])
        ]
    mod = 998244353
    return (
        sum(v > u for a in perms for v, u in combinations(a, 2))
        * pow(len(perms), -1, mod)
        % mod
    )
