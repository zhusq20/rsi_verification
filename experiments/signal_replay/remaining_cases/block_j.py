"""Small scheduling and game instances, part 10."""

from functools import lru_cache
from . import task, limit, lines, ints, draw, arrays


@task(
    2150,
    "Maintain the queue of people and move a blocked request to the back with the next seat.",
    arrays([draw(2150 + j).choices(list(range(1, j + 1)), k=j) for j in range(2, 17)]),
)
def seats(x):
    n, *a = ints(x)
    limit(n < 300)
    taken = [0] * n
    todo = list(enumerate(a, 1))
    for t, place in todo:
        if taken[place - 1]:
            todo.append((t, place % n + 1))
        else:
            taken[place - 1] = t
    return taken


def designs():
    patterns = [
        ("RRRR",) * 4,
        ("RRRR", "RRRR", "GGGG", "GGGG"),
        ("RRGG",) * 4,
        ("RRBB", "RRBB", "GGBB", "GGBB"),
    ]
    for h, w in [(4, 4), (2, 4), (3, 3)]:
        for grid in patterns:
            yield lines(1, (h, w), *grid)


@task(
    2233,
    "Undo a last stamp whenever its remaining visible squares have one color, searching by stamp count.",
    designs(),
)
def stamps(x):
    n, *rows = x.splitlines()
    n = int(n)
    limit(n <= 2)
    grid = "".join(rows[n:])
    colors = [sum(1 << i for i, t in enumerate(grid) if t == c) for c in "RGB"]
    all_m = (1 << 16) - 1
    masks = set()
    for h, w in map(ints, rows[:n]):
        for i in range(1 - h, 4):
            for j in range(1 - w, 4):
                masks.add(
                    sum(
                        1 << (4 * a + b)
                        for a in range(max(i, 0), min(4, i + h))
                        for b in range(max(j, 0), min(4, j + w))
                    )
                )
    todo = [(all_m, 0)]
    seen = {all_m}
    for mask, d in todo:
        if not mask:
            return d
        for t in masks:
            keep = mask & t
            if (
                keep
                and (mask ^ keep) not in seen
                and any(keep & c == keep for c in colors)
            ):
                todo.append((mask ^ keep, d + 1))
                seen.add(mask ^ keep)
    raise ValueError(x)


def candies():
    r = draw(2246)
    for n in [2, 3, 4]:
        for t in range(1, 6):

            def count():
                v = r.choices(range(n), k=t)
                return [v.count(i) for i in range(n)]

            yield lines(n, *zip(count(), count()))


@task(
    2246,
    "Recursively solve all choices of the maximizing and minimizing player until the two vectors agree.",
    candies(),
)
def decrease(x):
    (n,), *rows = map(ints, x.splitlines())
    a, b = zip(*rows)
    limit(n <= 5 and sum(a) <= 14)

    @lru_cache(None)
    def options(v):
        return [v[:i] + (k - 1,) + v[i + 1 :] for i, k in enumerate(v) if k]

    @lru_cache(None)
    def dp(p, q):
        if p == q:
            return 0
        return 1 + max(min(dp(u, v) for v in options(q)) for u in options(p))

    return dp(a, b)


def intervals():
    r = draw(2248)
    for n in [1, 2, 3, 4, 5, 6, 7] * 2:
        yield lines(n, *[sorted(r.sample(range(-8, 9), 2)) for i in range(n)])


@task(
    2248,
    "Try each next segment and project the previous point to it. Moving farther cannot save more than its cost.",
    intervals(),
)
def walk(x):
    (n,), *a = map(ints, x.splitlines())
    limit(n <= 10)

    @lru_cache(None)
    def opt(z, s):
        if not s:
            return abs(z)
        return max(
            abs(z - v) + opt(v, s - {j})
            for j in s
            for v in [max(a[j][0], min(a[j][1], z))]
        )

    return opt(0, frozenset(range(n)))


def targets():
    r = draw(2295)
    for i in range(14):
        n = 1 + i % 5
        yield lines((n, 5, 1 + i % 4), *r.choices(range(1, 18), k=n))


@task(2295, "Try every legal next target with memoized health tuples.", targets())
def attacks(x):
    n, a, b, *h = ints(x)
    limit(n <= 5 and max(h) <= 28)

    @lru_cache(None)
    def solve(z):
        if max(z) <= 0:
            return 0
        return 1 + min(
            solve(
                tuple(sorted(max(0, w - (a if j == k else b)) for k, w in enumerate(z)))
            )
            for j, v in enumerate(z)
            if v
        )

    return solve(tuple(h))


def digits():
    r = draw(2332)
    for i in range(15):
        n = i % 9 + 2
        m = r.randint(0, n)
        yield lines(
            (n, m),
            *[
                (u, r.choice([v for v in range(1, n + 1) if v != u]))
                for u in r.sample(range(1, n + 1), m)
            ],
        )


@task(2332, "Test all binary finger states against the implications.", digits())
def hands(x):
    (n, m), *rules = map(ints, x.splitlines())
    limit(n <= 15)
    return sum(
        all(not ((mask >> (u - 1)) & 1) or ((mask >> (v - 1)) & 1) for u, v in rules)
        for mask in range(1 << n)
    )


def grids():
    r = draw(2339)
    for i in range(16):
        n = i % 4 + 2
        m = i % 5 + 2
        a = ["."] + r.choices("..#", k=n * m - 2) + ["."]
        yield lines([n, m], *["".join(a[j : j + m]) for j in range(0, n * m, m)])


@task(
    2339,
    "Count paths to each open square by summing its upper and left predecessors.",
    grids(),
)
def monotone(x):
    h, *rows = x.splitlines()
    n, m = ints(h)
    limit(len(rows) == n and all(len(s) == m for s in rows))
    d = [1] + [0] * (m - 1)
    for s in rows:
        for i, t in enumerate(s):
            if t == "#":
                d[i] = 0
            elif i:
                d[i] = (d[i - 1] + d[i]) % 1000000007
    return d[-1]


def components():
    r = draw(2386)
    for n in range(2, 16):
        yield lines(
            n,
            r.choices(range(1, 30), k=n),
            *[(j, r.randrange(1, j)) for j in range(2, n + 1)],
            4,
            *[r.sample(range(1, n + 1), 2) for _ in range(4)],
        )


@task(
    2386,
    "Remove the whole query path and sum the weights of each remaining connected component.",
    components(),
)
def parts(x):
    (n,), w, *rows = map(ints, x.splitlines())
    limit(n <= 60)
    adj = [[] for _ in range(n + 1)]
    for a, b in rows[: n - 1]:
        adj[a].append(b)
        adj[b].append(a)
    out = []
    for a, b in rows[n:]:
        todo = [(a, {a})]
        for u, path in todo:
            if u == b:
                break
            todo.extend((v, path | {v}) for v in adj[u] if v not in path)
        remaining = set(range(1, n + 1)) - path
        best = 0
        while remaining:
            comp = [remaining.pop()]
            for u in comp:
                for v in adj[u]:
                    if v in remaining:
                        comp.append(v)
                        remaining.remove(v)
            best = max(best, sum(w[j - 1] for j in comp))
        out.append(best)
    return out
