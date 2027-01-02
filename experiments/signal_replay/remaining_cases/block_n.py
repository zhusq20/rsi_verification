"""Short paths and exhaustive allocation checks."""

from functools import lru_cache
from itertools import product
from . import task, limit, lines, ints, draw


def graphs():
    r = draw(3284)
    for i in range(15):
        mod = [3, 5, 7, 9, 11][i % 5]
        n = i // 3 + 1
        edges = [(r.randrange(1, j), j, r.randrange(mod)) for j in range(2, n + 1)]
        if n == 1 or i % 2:
            edges.append((n, r.randint(1, n), r.randrange(mod)))
        queries = [(1, n, j) for j in range(mod)] + [(n, 1, 0), (1, 1, 1)]
        yield lines((n, len(edges), len(queries), mod), *edges, *queries)


@task(
    3284,
    "Start from each destination with cost zero and prepend edges until the vertex-residue states stabilize.",
    graphs(),
)
def walk(x):
    n, m, q, mod, *a = ints(x)
    limit(n * mod <= 20000 and q <= 500)
    g = [[] for _ in range(n + 1)]
    for j in range(0, m * 3, 3):
        u, v, w = a[j : j + 3]
        g[u].append((v, w))
        g[v].append((u, w))

    @lru_cache(None)
    def reach(t):
        todo = [(t, 0)]
        seen = set(todo)
        while todo:
            u, z = todo.pop()
            for v, w in g[u]:
                p = (v, (2 * z + w) % mod)
                if p not in seen:
                    seen.add(p)
                    todo.append(p)
        return seen

    return [
        "YES" if (a[j], a[j + 2]) in reach(a[j + 1]) else "NO"
        for j in range(3 * m, len(a), 3)
    ]


def studies():
    r = draw(3288)
    for i in range(16):
        n = i // 4 + 1
        s = i % 4 + 2
        yield lines(
            (n, s),
            *[
                (r.randint(0, s), *sorted(r.choices(range(1, 6), k=2)))
                for _ in range(n)
            ],
        )


@task(
    3288,
    "Test all study allocations, choosing the best endpoint weight separately for each signed margin.",
    studies(),
)
def exams(x):
    n, s, *a = ints(x)
    limit(n <= 6 and (s + 1) ** n <= 500000)
    return min(
        sum(p)
        for p in product(range(s + 1), repeat=n)
        if sum(
            max(a[3 * j + k] * (h - a[3 * j]) for k in [1, 2]) for j, h in enumerate(p)
        )
        >= 0
    )


def paths(n, e):
    graph = [[] for _ in range(n)]
    for i, j in e:
        graph[i - 1].append(j - 1)
        graph[j - 1].append(i - 1)

    def visit(p):
        u = p[-1]
        if len(p) >= 2 and len(graph[u]) == 1 and u > p[0]:
            yield p
        for v in graph[u]:
            if v not in p:
                yield from visit(p + [v])

    for i in range(n):
        if len(graph[i]) == 1:
            yield from visit([i])


def stone_tests():
    r = draw(3347)
    for i in range(16):
        n = i // 2 + 2
        e = [(r.randrange(1, j), j) for j in range(2, n + 1)]
        moves = r.choices(list(paths(n, e)), k=i % 5)
        a = [sum(j in p for p in moves) for j in range(n)]
        if i % 2:
            a[r.randrange(n)] += 1
        yield lines(n, a, *e)


@task(
    3347,
    "Enumerate leaf-to-leaf paths and search the reachable pile vectors by direct subtraction.",
    stone_tests(),
)
def stones(x):
    n, *a = ints(x)
    limit(n <= 10 and sum(a[:n]) < 60)
    p = list(paths(n, zip(a[n::2], a[n + 1 :: 2])))

    @lru_cache(None)
    def ok(state):
        if not any(state):
            return True
        return any(
            ok(tuple(v - (i in s) for i, v in enumerate(state)))
            for s in p
            if all(state[i] > 0 for i in s)
        )

    return "YES" if ok(tuple(a[:n])) else "NO"


def garden():
    r = draw(3395)
    for i in range(15):
        n = i // 3 + 1
        yield lines(
            (n, [1, 5, 24][i % 3]),
            *[
                (r.choice([1, 3, 5, 7, 10**18]), r.choice([1, 2, 4, 10**9]))
                for _ in range(n)
            ],
        )


@task(
    3395,
    "Materialize the first K flowers of each kind and sort the multiset. Use direct indexing for a single kind.",
    garden(),
)
def flowers(x):
    n, k, *a = ints(x)
    if n == 1:
        return a[0] + (k - 1) * a[1]
    limit(n * k < 100000)
    return sorted(w + t * d for w, d in zip(a[::2], a[1::2]) for t in range(k))[k - 1]


def boxes():
    r = draw(3406)
    for d in range(2, 7):
        a = r.choices([1, 3, 4, 30, 100, 300], k=d)
        for s in (0, sum(a) // 2, sum(a)):
            yield lines(d, *a, s)


@task(
    3406,
    "Inclusion and exclusion over faces of the simplex. Enumerate every subset of dimensions.",
    boxes(),
)
def volume(x):
    n, *a = ints(x)
    s = a.pop()
    limit(n <= 16)
    return (
        sum(
            (-1) ** sum(b) * max(0, s - sum(i * j for i, j in zip(a, b))) ** n
            for b in product(range(2), repeat=n)
        )
        % 1000000007
    )


def wakeups():
    r = draw(3433)
    for n in range(1, 14):
        yield lines(
            n, *[(r.randint(1, 100000), r.randint(1, 100000)) for j in range(n)]
        )
    for t in [10799, 10800, 10801]:
        yield lines(2, (1, 100), (t - 100, 1))


@task(
    3433,
    "Enumerate the wakeups placed at the left endpoint of the inclusive circular interval.",
    wakeups(),
)
def awake(x):
    n, *a = ints(x)
    limit(n <= 1000)
    w = [sum(a[:j]) % 86400 for j in range(1, 2 * n, 2)]
    return max(sum((j - i) % 86400 <= 10800 for j in w) for i in w)


def weights():
    r = draw(3461)
    for n in range(1, 9):
        for _ in range(2):
            yield lines(n, r.choices([1, 2, 5, 33, 10**9], k=n))


@task(
    3461,
    "Enumerate remaining block sets. Sum first costs with their order multiplicities and recursively add suffix costs.",
    weights(),
)
def removal(x):
    n, *a = ints(x)
    limit(n <= 13)

    @lru_cache(None)
    def costs(s):
        if s == 0:
            return 1, 0
        ways = total = 0
        for i in range(n):
            if s >> i & 1:
                left = r = i
                while left > 0 and s >> (left - 1) & 1:
                    left -= 1
                while s >> (r + 1) & 1:
                    r += 1
                w, t = costs(s ^ (1 << i))
                ways += w
                total += w * sum(a[left : r + 1]) + t
        return ways, total

    return costs((1 << n) - 1)[1] % 1000000007


def portals():
    r = draw(3481)
    for n in range(2, 10):
        for k in [n - 1, 10**18 - n]:
            yield lines((n, k), r.choices(range(1, n + 1), k=n))


@task(
    3481,
    "Follow the orbit until a repeated town, then read the index on the explicit cycle.",
    portals(),
)
def jump(x):
    n, k, *a = ints(x)
    limit(n <= 2000)
    path = []
    i = 1
    while i not in path:
        path.append(i)
        i = a[i - 1]
    h = path.index(i)
    if k < len(path):
        return path[k]
    return path[h + (k - h) % (len(path) - h)]
