"""Direct finite checks for the next training block."""

from . import task, limit, draw, lines, ints, cases
from functools import lru_cache


def arrivals():
    r = draw(2684)
    for i in range(12):
        yield lines(
            *[
                (
                    r.randint(8, 13),
                    r.randrange(60),
                    r.randrange(60),
                    r.randint(14, 22),
                    r.randrange(60),
                    r.randrange(60),
                )
                for _ in range(3)
            ]
        )


@task(
    2684,
    "Subtract times after conversion to seconds and split into hours, minutes and seconds. Skip the literal None example.",
    arrivals(),
)
def work(x):
    limit(x.strip() != "None")
    out = []
    for a, b, c, p, q, r in map(ints, x.splitlines()):
        diff = 3600 * (p - a) + 60 * (q - b) + r - c
        out.extend((diff // 3600, diff // 60 % 60, diff % 60))
    return out


@task(
    2711,
    "Use a canonical striped torus as a witness. Accept any valid solution by comparing neighbor color multisets at all cells.",
    cases(*range(1, 21)),
)
def torus(x):
    k = int(x)
    limit(k <= 25)
    return lines(k, *[[j] * k for j in range(1, k + 1)])


def waste():
    r = draw(2747)
    for i in range(15):
        n = 1 + i % 7
        yield lines([n, r.randint(1, 22)], sorted(r.sample(range(1, 30), n)))


@task(
    2747,
    "Enumerate partitions into trips. For each trip walk out empty and collect in decreasing order on the way back.",
    waste(),
)
def robot(x):
    n, c, *a = ints(x)
    limit(n <= 9)

    def energy(t):
        b = sorted([w for i, w in enumerate(a) if t >> i & 1], reverse=True) + [0]
        return (
            c * len(b)
            + b[0]
            + sum((w - u) * (j + 2) ** 2 for j, (w, u) in enumerate(zip(b, b[1:])))
        )

    @lru_cache(None)
    def solve(t):
        if not t:
            return 0
        return min(
            energy(s) + solve(t ^ s)
            for s in range(1, t + 1)
            if s & -s == t & -t and s & t == s
        )

    return solve((1 << n) - 1)


@task(
    2757,
    "Count shortest walks by BFS in the wrapped grid, treating opposite moves as separate choices in width two.",
    cases(
        *[
            (a, b, 0, 0, i, j)
            for a, b in [(2, 4), (3, 5), (4, 6), (6, 9)]
            for i, j in [(1, 0), (0, 1), (a - 1, b - 1), (a // 2, b // 2)]
        ]
    ),
)
def wrap(x):
    n, m, r, c, t, k = ints(x)
    limit(n * m <= 500)
    d = {(r, c): 0}
    ways = {(r, c): 1}
    todo = [(r, c)]
    for i, j in todo:
        for v in [
            ((i - 1) % n, j),
            ((i + 1) % n, j),
            (i, (j - 1) % m),
            (i, (j + 1) % m),
        ]:
            if v not in d:
                d[v] = d[i, j] + 1
                ways[v] = 0
                todo.append(v)
            if d[v] == d[i, j] + 1:
                ways[v] += ways[i, j]
    return ways[t, k] % 100000007


def dice_cases():
    for span in (1, 5, 9):
        for picks in ("344", "343", "334", "433", "443", "434"):
            grid = []
            for t in picks:
                s = ["."] * (2 * span + 1)
                s[span] = "o"
                s[2 * span if t == "3" else 0] = t
                grid.append("".join(s))
            yield lines([3, 2 * span + 1], *grid)


@task(
    2772,
    "Use mixed straight roll targets one modulo four steps away, with directions fixed by the first example. Match a Manhattan lower bound.",
    dice_cases(),
)
def rolls(x):
    from itertools import permutations

    h, *grid = x.splitlines()
    starts = [(i, j) for i, s in enumerate(grid) for j, t in enumerate(s) if t == "o"]
    goals = [
        (i, j, t) for i, s in enumerate(grid) for j, t in enumerate(s) if t.isdigit()
    ]
    limit(
        len(starts) == len(goals) == 3
        and len({t for a, b, t in goals}) >= 2
        and not set(x) & set("xX")
    )

    def dist(a, b):
        return abs(a[0] - b[0]) + abs(a[1] - b[1])

    lower = min(sum(map(dist, starts, arr)) for arr in permutations(goals))

    def aligned(a, b):
        i, j = a
        u, v, t = b
        return dist(a, b) % 4 == 1 and (
            (i == u and ((v < j and t == "4") or (v > j and t == "3")))
            or (j == v and u > i and t == "5")
        )

    limit(
        all(aligned(a, b) for a, b in zip(starts, goals))
        and sum(map(dist, starts, goals)) == lower
    )
    return lower


def black_blocks():
    r = draw(2774)
    for i in range(15):
        n = i % 4 + 1
        m = i % 5 + 1
        yield lines([n, m], *["".join(r.choices("#.", k=m)) for _ in range(n)])


@task(
    2774,
    "Check that every required black square has an eligible partner.",
    black_blocks(),
)
def patch(x):
    h, *grid = x.splitlines()
    n, m = ints(h)
    limit(len(grid) == n and all(len(s) == m for s in grid))
    black = {(i, j) for i, s in enumerate(grid) for j, t in enumerate(s) if t == "#"}
    return (
        "Yes"
        if all(
            black & {(i - 1, j), (i + 1, j), (i, j - 1), (i, j + 1)} for i, j in black
        )
        else "No"
    )


@task(
    2876,
    "Enumerate all permutations and reject the forbidden absolute displacement.",
    cases(*[(n, k) for n in range(2, 8) for k in range(1, n)]),
)
def disliked(x):
    from itertools import permutations

    n, k = ints(x)
    limit(n <= 8)
    return sum(
        all(abs(i - t) != k for i, t in enumerate(s)) for s in permutations(range(n))
    )


def portals():
    from itertools import combinations

    r = draw(2896)
    for i in range(15):
        n = 3 + i % 5
        edges = list(combinations(range(1, n + 1), 2))
        r.shuffle(edges)
        m = r.randint(n, len(edges))
        yield lines((n, m), *edges[:m])


@task(
    2896,
    "Search all simple paths between new road endpoints that use only old roads and visit home.",
    portals(),
)
def cycling(x):
    (n, m), *edges = map(ints, x.splitlines())
    limit(n <= 10)
    neighbors = [[] for i in range(n + 1)]
    ans = []
    for u, v in edges:

        def home(a, visited):
            if a == v:
                return 1 in visited
            return any(home(z, visited | {z}) for z in neighbors[a] if z not in visited)

        ans.append("Yes" if home(u, {u}) else "No")
        neighbors[u].append(v)
        neighbors[v].append(u)
    return ans


@task(
    2931,
    "Enumerate every tuple up to the sum limit and inspect its two adjacent order statistics.",
    cases(
        *[
            (n, m, left, r)
            for n in range(2, 6)
            for m in range(1, n)
            for left, r in [(1, 3), (3, 5)]
        ]
    ),
)
def equal_adjacent(x):
    from itertools import product

    n, m, left, r = ints(x)
    limit(n <= 7 and (r + 1) ** n < 100000)
    return sum(
        s[m - 1] == s[m]
        for t in product(range(r + 1), repeat=n)
        if left <= sum(t) <= r
        for s in [sorted(t, reverse=True)]
    )


@task(
    2999,
    "Propagate the set reached by a left jump, a right jump or staying.",
    cases(1, 2, 3, 4, 5, 7, 9, 10, 15, 16, 23, 45, 100, 199),
)
def jump(x):
    target = int(x)
    limit(target < 1000)
    reachable = {0}
    i = 0
    while target not in reachable:
        i += 1
        reachable = {a + d for a in reachable for d in (-i, 0, i)}
    return i


@task(
    3011,
    "Enumerate all binary matrices and count distinct row and column summaries.",
    cases(*[(n, m) for n in range(1, 6) for m in range(1, 6) if n * m <= 10]),
)
def summaries(x):
    n, m = ints(x)
    limit(n * m <= 12)
    seen = set()
    for mask in range(1 << (n * m)):
        left = [m + 1] * n
        top = [n + 1] * m
        bottom = [0] * m
        for k in range(n * m):
            if (mask >> k) & 1:
                i, j = divmod(k, m)
                left[i] = min(left[i], j + 1)
                top[j] = min(top[j], i + 1)
                bottom[j] = i + 1
        seen.add(tuple(left + top + bottom))
    return len(seen)
