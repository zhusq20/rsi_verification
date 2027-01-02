"""Constructed training checks for no-archive questions, part 6."""

from itertools import combinations, product
from . import task, limit, draw, lines, ints


def offerings():
    for t in range(1, 8):
        for d in [0, 1]:
            yield lines(3, (2, 1), (1, -2 * t), (0, t * t + d))
    yield lines(0)


@task(
    1319,
    "Find a positive integral common zero of the two power totals with and without the first ritual, using small quadratic instances.",
    offerings(),
)
def ritual(x):
    (n,), *a = map(ints, x.splitlines())
    limit(all(p <= 2 and abs(v) <= 1000 for p, v in a) and n < 25)
    c = [sum(v for e, v in a if e == p) for p in range(3)]
    if not c[2]:
        return "Yes 1" if not any(c) else "No"
    u, r = divmod(-c[1], 2 * c[2])
    return f"Yes {u}" if not r and u > 0 and c[0] + u * (c[1] + u * c[2]) == 0 else "No"


def positions():
    r = draw(1358)
    for i in range(15):
        n = 2 + i % 7
        yield lines(n, *[r.choices(range(1, 18), k=2) for _ in range(n)])


@task(
    1358,
    "Enumerate both possible placements for every flag, checking all distances.",
    positions(),
)
def flags(x):
    (n,), *ps = map(ints, x.splitlines())
    limit(n <= 14)
    return max(min(abs(u - v) for u, v in combinations(a, 2)) for a in product(*ps))


def fixture():
    r = draw(1394)
    for i in range(14):
        n = 2 + i
        yield lines(
            [n, 6],
            *[(r.randrange(j), j) for j in range(1, n)],
            (1, 0, 0, 9),
            (2, 1, 0, 7),
            (1, 0, 0, 0),
            (2, 0, 7, 4),
            (1, 1, 3, 5),
            (1, n - 1, 0, 0),
        )


@task(
    1394,
    "Traverse the specified rooted subtree anew for each count or change.",
    fixture(),
)
def brightness(x):
    (n, q), *a = map(ints, x.splitlines())
    limit(n * q <= 200000)
    v = [0] * n
    child = [[] for _ in v]
    out = []
    for i, j in a[: n - 1]:
        child[i].append(j)
    for t, r, left, h in a[n - 1 :]:
        nodes = [r]
        for u in nodes:
            nodes.extend(child[u])
        if t == 1:
            out.append(sum(left <= v[j] <= h for j in nodes))
        else:
            for j in nodes:
                if v[j] == left:
                    v[j] = h
    return out


@task(
    1396,
    "Unfold the rectangle and count reflected copies of the destination within the allowed radius.",
    [
        lines([w, h, v, t, 1, 1, w - 1, h - 1])
        for w, h in [(4, 6), (3, 3), (6, 5)]
        for v, t in [(1, 1), (2, 3), (5, 3), (3, 10), (4, 6)]
    ],
)
def mirrors(x):
    w, h, v, t, a, b, c, d = ints(x)
    r = v * t
    limit(r * r <= 100000)

    def axis(j, p):
        k = r // (2 * j) + 2
        return [2 * j * i + z for i in range(-k, k + 1) for z in [p, -p]]

    return sum(
        (a - i) ** 2 + (b - j) ** 2 <= r * r for i, j in product(axis(w, c), axis(h, d))
    )


def directions():
    r = draw(1421)
    for i in range(14):
        n = 3 + i % 6
        yield lines(n, *[(j, r.randrange(1, j)) for j in range(2, n + 1)])


@task(
    1421,
    "Enumerate orientations and compute the maximum reverse cost over ordered paths. Formula verified at https://atcoder.jp/contests/mujin-pc-2017/tasks/mujin_pc_2017_d?lang=en",
    directions(),
)
def orient(x):
    (n,), *edges = map(ints, x.splitlines())
    limit(n <= 10)
    best = n
    count = 0
    for dirs in product(range(2), repeat=n - 1):
        adj = [[] for i in range(n + 1)]
        for (a, b), c in zip(edges, dirs):
            adj[a].append((b, c))
            adj[b].append((a, 1 - c))
        worst = 0
        for u in range(1, n + 1):
            seq = [(u, 0, 0)]
            for a, par, d in seq:
                worst = max(d, worst)
                seq.extend((b, a, d + c) for b, c in adj[a] if b != par)
        if worst < best:
            best = worst
            count = 0
        count += best == worst
    return count % 1000000007


@task(
    1459,
    "Enumerate all sets of happy children, checking exact spending when all are counted.",
    [
        lines([len(t), q], t)
        for t in [(1, 3), (3, 2, 4), (6, 4, 2, 7), (3, 3, 3)]
        for q in [1, 5, sum(t), sum(t) + 1]
    ],
)
def sweets(x):
    n, q, *t = ints(x)
    limit(n <= 16)
    return max(
        k
        for k in range(n + 1)
        for s in combinations(t, k)
        if sum(s) == q or (k < n and sum(s) < q)
    )


@task(
    1467,
    "Place the required substring at every compatible alignment and fill the rest with a.",
    [
        lines(a, b)
        for a in ("?", "b?", "?b??", "a?c?", "??????", "z?z??")
        for b in ("a", "bc", "abc")
    ],
)
def fill(x):
    a, b = x.split()
    return min(
        (
            (a[:i] + b + a[i + len(b) :]).replace("?", "a")
            for i in range(len(a) - len(b) + 1)
            if all(u in (v, "?") for u, v in zip(a[i:], b))
        ),
        default="UNRESTORABLE",
    )


@task(
    1475,
    "Compare the elapsed time after the date with zero and the tolerance.",
    [
        lines([a, k, b])
        for a, k in [(1, 3), (2, 5), (3, 8)]
        for b in [1, k, k + 1, k + a, k + a + 1]
    ],
)
def dates(x):
    a, k, b = ints(x)
    return "delicious" if b <= k else "safe" if b <= k + a else "dangerous"


def mazes():
    r = draw(1494)
    for i in range(15):
        n = 2 + i % 6
        pairs = list(product(range(1, n), ("left", "right")))
        edges = r.sample(
            list(product(pairs, repeat=2)), (i * 3 + 1) % (4 * (n - 1) + 1)
        )
        yield lines((n, len(edges)), *[(*u, ":", *v) for u, v in edges])


@task(
    1494,
    "Enumerate descending paths and reject a prefix containing both ends of any disappearance rule.",
    mazes(),
)
def dungeon(x):
    h, *rows = x.splitlines()
    n, m = ints(h)
    limit(n <= 15)
    conflicts = []
    for s in rows:
        a, b, _, u, v = s.split()
        conflicts.append({(int(a), b), (int(u), v)})
    paths = [set()]
    for i in range(1, n):
        paths = [
            q
            for s in paths
            for d in ("left", "right")
            if not any(e <= (s | {(i, d)}) for e in conflicts)
            for q in [s | {(i, d)}]
        ]
        if not paths:
            return i
    return n


def cuts():
    r = draw(1503)
    for i in range(16):
        n = 3 + i % 8
        yield lines(n, *[(j, r.randint(1, j - 1)) for j in range(2, n + 1)])


@task(
    1503,
    "Exhaust the game graph after each tree edge removal, retaining only the root component.",
    cuts(),
)
def winner(x):
    from functools import lru_cache

    (n,), *edges = map(ints, x.splitlines())
    limit(n <= 14)

    @lru_cache(None)
    def wins(left):
        for i in left:
            reach = {1}
            for _ in range(n):
                for j in left - {i}:
                    a, b = edges[j]
                    if a in reach or b in reach:
                        reach.update((a, b))
            if not wins(frozenset(j for j in left if set(edges[j]) <= reach)):
                return True
        return False

    return "Alice" if wins(frozenset(range(n - 1))) else "Bob"


def three():
    r = draw(1584)
    for n in range(1, 16):
        yield lines(n, *["".join(r.choices("acdd", k=n)) for i in range(3)])


@task(1584, "At each position keep a most frequent symbol.", three())
def letters(x):
    _, a, b, c = x.split()
    return sum(3 - max(t.count(v) for v in t) for t in zip(a, b, c))
