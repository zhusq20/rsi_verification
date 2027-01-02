"""Independent small examples for training tasks, part 8."""

from itertools import product, combinations
from . import task, limit, lines, ints, draw, arrays, cases


@task(
    1732,
    "Search the state graph of acquired color sets with rotation and single-color moves.",
    [
        lines((n, i % 5 + 1), draw(1732 + i).choices(range(1, 18), k=n))
        for i in range(14)
        for n in [2 + i % 7]
    ],
)
def slimes(x):
    import heapq

    n, t, *a = ints(x)
    limit(n <= 12)
    goal = (1 << n) - 1
    queue = [(0, 0)]
    seen = set()
    while queue:
        d, s = heapq.heappop(queue)
        if s == goal:
            return d
        if s in seen:
            continue
        seen.add(s)
        heapq.heappush(queue, (d + t, ((s << 1) & goal) | (s >> (n - 1))))
        for i, v in enumerate(a):
            if not (s >> i) & 1:
                heapq.heappush(queue, (d + v, s | 1 << i))


@task(
    1751,
    "Simultaneously halve all integers until at least one number is odd.",
    arrays(
        [
            [a * (2 ** (n % 7)) for a in draw(1751 + n).choices(range(1, 26), k=n)]
            for n in range(1, 16)
        ]
    ),
)
def halves(x):
    n, *a = ints(x)
    j = 0
    while all(t % 2 == 0 for t in a):
        a = [t // 2 for t in a]
        j += 1
    return j


def fishes():
    r = draw(1795)
    for i in range(16):
        n = 1 + i % 9
        yield lines(n, *[r.choices(range(-2, 3), k=2) for j in range(n)])


@task(1795, "Try every nonempty set of fish and test pairwise dot products.", fishes())
def box(x):
    (n,), *rows = map(ints, x.splitlines())
    limit(n <= 14)
    return sum(
        all(a * c + b * d for (a, b), (c, d) in combinations(s, 2))
        for k in range(1, n + 1)
        for s in combinations(rows, k)
    )


def line_game():
    r = draw(1815)
    for i in range(15):
        n = 1 + i % 4
        yield lines((n, 9, i % 6 + 1), sorted(r.sample(range(1, 9), n)))


@task(
    1815,
    "Search each integer time step with position and counters for coins not yet available or collected.",
    line_game(),
)
def bears(x):
    n, e, t, *a = ints(x)
    limit(n <= 4 and e <= 15 and t <= 8)
    # -1 undistributed, -2 collected, 0 available.
    start = (-1,) * n
    seen = {(0, start)}
    todo = [(0, start, 0)]
    for i, state, d in todo:
        if i == e and all(v == -2 for v in state):
            return d
        for j in range(max(0, i - 1), min(e, i + 1) + 1):
            up = [v - 1 if v > 0 else v for v in state]
            if j in a:
                z = a.index(j)
                if up[z] == -1:
                    up[z] = t
                elif up[z] == 0:
                    up[z] = -2
            u = tuple(up)
            if (j, u) not in seen:
                seen.add((j, u))
                todo.append((j, u, d + 1))
    raise ValueError(x)


@task(
    1827,
    "Count noncollinear triples containing each target with signed oriented areas and include boundaries.",
    cases(
        *[
            (n, m, 0, 0, i, j)
            for n, m in [(3, 3), (4, 4), (3, 5), (5, 4)]
            for i, j in [(1, 0), (1, 1), (2, 2), (1, 2)]
        ]
    ),
)
def tris(x):
    n, m, a, b, u, v = ints(x)
    limit(n * m <= 28)

    def area(p, q, r):
        return (q[0] - p[0]) * (r[1] - p[1]) - (q[1] - p[1]) * (r[0] - p[0])

    def inside(h, i, j, p):
        t = (area(h, i, p), area(i, j, p), area(j, h, p))
        return min(t) >= 0 or max(t) <= 0

    return abs(
        sum(
            inside(i, j, k, (a, b)) - inside(i, j, k, (u, v))
            for i, j, k in combinations(product(range(n), range(m)), 3)
            if area(i, j, k)
        )
    )


@task(
    1828,
    "Enumerate the tiny multiplication game's reachable states on boards of at most eleven values.",
    [
        lines([p, 3], [1, g, p - 1], [1, g, 1], [2, 1, g, 2])
        for p in [3, 5, 7, 11]
        for g in range(2, min(6, p))
    ],
)
def board(x):
    (p, n), *rows = map(ints, x.splitlines())
    limit(p <= 11)
    out = []
    for k, *pieces, goal in rows:
        seen = {1}
        todo = [1]
        for a in todo:
            for j in pieces:
                b = a * j % p
                if b not in seen:
                    seen.add(b)
                    todo.append(b)
        out.append(int(goal in seen))
    return out


@task(
    1836,
    "Pair the smallest unused index with every permitted partner and decrement the appropriate counter.",
    cases(
        *[
            (t, a, b, t - a - b)
            for t in (2, 4, 6)
            for a in (0, 1)
            for b in range(3)
            if a + b <= t
        ]
    ),
)
def pairs(x):
    n, *req = ints(x)
    limit(n <= 10)

    def ways(unmatched, counts):
        if not unmatched:
            return 1
        i = min(unmatched)
        total = 0
        for d, k in enumerate(counts):
            j = i + d + 1
            if k and j in unmatched:
                total += ways(
                    unmatched - {i, j}, counts[:d] + [k - 1] + counts[d + 1 :]
                )
        return total

    return ways(set(range(2 * n)), req)


def streets():
    r = draw(1858)
    for i in range(13):
        n = 2 + i % 4
        m = 2 + i % 5
        z = list(product(range(1, n + 1), range(1, m + 1)))
        q = [a + b for a, b in [r.sample(z, 2) for j in range(4)]]
        yield lines(
            [n, m, len(q)],
            "".join(r.choices("WE", k=n)),
            "".join(r.choices("NS", k=m)),
            *q,
        )


@task(1858, "Run a directed breadth-first search from each query origin.", streets())
def distance(x):
    h, row, col, *qs = x.splitlines()
    n, m, q = ints(h)
    limit(n * m * q <= 100000)
    out = []
    for a, b, c, d in map(ints, qs):
        seen = {(a, b)}
        todo = [(a, b, 0)]
        for i, j, t in todo:
            if i == c and j == d:
                out.append(t)
                break
            for u, v in [
                (i, j + (1 if row[i - 1] == "E" else -1)),
                (i + (1 if col[j - 1] == "S" else -1), j),
            ]:
                if 1 <= u <= n and 1 <= v <= m and (u, v) not in seen:
                    seen.add((u, v))
                    todo.append((u, v, t + 1))
        else:
            out.append(-1)
    return out
