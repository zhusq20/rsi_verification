"""Enumerate possible labels, sets and short transitions."""

from itertools import permutations, product
from . import task, limit, lines, ints, draw, cases, arrays


def vals():
    r = draw(3504)
    for j in range(1, 9):
        yield r.choices([1, 3, 5, 7, 10**5], k=2 * j)
        yield r.choices([1, 1, 2], k=2 * j)


@task(
    3504,
    "Try every distinct ordered pair of values for the two parities, allowing new values.",
    arrays(vals()),
)
def alternating(x):
    n, *a = ints(x)
    limit(n < 100)
    return min(
        sum(v != p[i % 2] for i, v in enumerate(a))
        for p in permutations(set(a) | {1, 2}, 2)
    )


def favorite():
    r = draw(3510)
    for n in range(2, 17):
        s = r.choices("01", k=n)
        s[r.randrange(n)] = "1"
        yield lines(n, *[(r.randrange(1, i), i) for i in range(2, n + 1)], "".join(s))


@task(
    3510,
    "Expand the ball one edge at a time from every favorite vertex and deduplicate vertex sets.",
    favorite(),
)
def balls(x):
    *e, s = x.split()
    n, *a = map(int, e)
    limit(n <= 200)
    adj = [set() for i in range(n)]
    for i, j in zip(a[::2], a[1::2]):
        adj[i - 1].add(j - 1)
        adj[j - 1].add(i - 1)
    possible = set()
    for j, t in enumerate(s):
        if t == "0":
            continue
        b = {j}
        while True:
            possible.add(frozenset(b))
            if len(b) == n:
                break
            b = b.union(*(adj[u] for u in b))
    return len(possible)


@task(
    3512,
    "Apply every ordered pair move to the reachable tuples and retain distinct results.",
    cases(*product(range(2, 6), range(1, 5))),
)
def outcomes(x):
    n, m = ints(x)
    limit(n <= 5 and m <= 6)
    s = {(0,) * n}
    for _ in range(m):
        new = set()
        for i, j in permutations(range(n), 2):
            for t in s:
                u = list(t)
                u[i] += 2
                u[j] += 1
                new.add(tuple(u))
        s = new
    return len(s) % 998244353


def ops():
    r = draw(3538)
    for n in range(1, 15):
        e = [(r.randrange(i), i) for i in range(1, n)]
        q = []
        for j in range(12):
            s, t = r.randrange(n), r.randrange(n)
            q.append(
                (0, s, t)
                if j % 3 == 2
                else (
                    1,
                    s,
                    t,
                    r.choice([0, 2, 15, 100000]),
                    r.choice([0, 2, 8, 100000]),
                )
            )
        yield lines((n, len(q)), *e, *q)


@task(
    3538,
    "Trace each unique path from its specified source and directly perform the progression update or sum.",
    ops(),
)
def decorate(x):
    it = iter(x.splitlines())
    n, q = ints(next(it))
    limit(n * q <= 50000)
    d = [set() for _ in range(n)]
    scores = [0] * n
    for j in range(n - 1):
        u, v = ints(next(it))
        d[u].add(v)
        d[v].add(u)
    ans = []
    for line in it:
        op, s, t, *p = ints(line)
        todo = [[s]]
        while todo:
            path = todo.pop()
            if path[-1] == t:
                break
            todo.extend(path + [u] for u in d[path[-1]] if u not in path)
        assert path[-1] == t
        if op:
            k, m = p
            for j, u in enumerate(path):
                scores[u] += k + j * m
        else:
            ans.append(sum(scores[i] for i in path) % 1000000007)
    return ans


def numbers():
    r = draw(3556)
    for i in range(15):
        n = 1 + i // 2
        yield lines(n, *r.choices([1, 2, 4, 8, 10**9], k=n))


@task(
    3556,
    "Enumerate the final order of labeled elements. Its minimum swap count is the inversion count. Increment to the running maximum.",
    numbers(),
)
def sorted_cost(x):
    n, *a = ints(x)
    limit(n <= 8)

    def cost(p):
        high = t = 0
        for j, i in enumerate(p):
            high = max(high, a[i])
            t += high - a[i] + sum(i < k for k in p[:j])
        return t

    return min(cost(p) for p in permutations(range(n)))


def cartesian():
    r = draw(3603)
    for i in range(14):
        n = 3 + i // 4
        all_edges = [(u, v) for u in range(1, n + 1) for v in range(1, u)]
        data = [n]
        for j in range(3):
            e = r.sample(all_edges, r.randint(1, len(all_edges)))
            data.extend([len(e), *e])
        yield lines(*data)


@task(
    3603,
    "Materialize the Cartesian product. Greedily include unblocked vertices in decreasing exponent order because weights dominate all lower levels and equal levels never touch.",
    cartesian(),
)
def independent(x):
    it = iter(ints(x))
    n = next(it)
    limit(n <= 12)
    adj = []
    for j in range(3):
        d = [set() for i in range(n + 1)]
        for i in range(next(it)):
            u, v = next(it), next(it)
            d[u].add(v)
            d[v].add(u)
        adj.append(d)
    blocked = set()
    total = 0
    for p in sorted(product(range(1, n + 1), repeat=3), key=sum, reverse=True):
        if p in blocked:
            continue
        total += 10 ** (18 * sum(p))
        for i in range(3):
            for v in adj[i][p[i]]:
                blocked.add(p[:i] + (v,) + p[i + 1 :])
    return total % 998244353


def shrines():
    r = draw(3484)
    for j in range(2, 10):
        p = r.sample(range(1, j + 1), j)
        yield lines((j, p[0], p[-1]), *[sorted((i, k)) for i, k in zip(p, p[1:])])
        yield lines((j, 1, j), *[(r.randrange(1, i), i) for i in range(2, j + 1)])


@task(
    3484,
    "Enumerate disjoint simple paths of equal size from the two prescribed starts. The equal-move rule omitted locally is in AOJ 1577.",
    shrines(),
)
def shrine_paths(x):
    n, u, v, *a = ints(x)
    if n % 2:
        return "No"
    adj = [[] for _ in range(n + 1)]
    for i, j in zip(a[::2], a[1::2]):
        adj[i].append(j)
        adj[j].append(i)

    def paths(h, seen):
        if len(seen) == n // 2:
            yield seen
        else:
            for w in adj[h]:
                if w not in seen:
                    yield from paths(w, seen | {w})

    return (
        "Yes"
        if any(not (p & q) for p in paths(u, {u}) for q in paths(v, {v}))
        else "No"
    )


def roads():
    r = draw(3596)
    for j, (h, w) in enumerate([(1, 2), (2, 2), (2, 3), (3, 2), (1, 5)]):
        for extra in [-1, 0, 1]:
            t = r.choices(range(1, 13), k=h * w + extra)
            yield lines((h, w), [t.count(i) for i in range(1, 13)])
    for h, w, t in [
        (1, 3, [3, 3, 3]),
        (3, 1, [2, 2, 2]),
        (2, 2, [5, 6, 4, 7]),
        (2, 2, [1, 12, 12, 12]),
        (2, 3, [12] * 6),
    ]:
        yield lines((h, w), [t.count(i) for i in range(1, 13)])


@task(
    3596,
    "Enumerate distinct tile placements from counts. Trace mutual road connections using the missing orientation diagram in AOJ 2452, Figure 1.",
    roads(),
)
def pipes(x):
    rows, w, *t = ints(x)
    n = w * rows
    limit(n <= 9 and sum(t) <= 10)
    types = ["", "UD", "LR", "UR", "DR", "DL", "UL", "UDR", "DLR", "UDL", "ULR", "UDLR"]
    stack = []

    def connected():
        seen = {0}
        todo = [0]
        while todo:
            i = todo.pop()
            if i == n - 1:
                return 1
            y, x = divmod(i, w)
            for uv, d, within in (
                ("UD", -w, y > 0),
                ("DU", w, y < rows - 1),
                ("LR", -1, x > 0),
                ("RL", 1, x < w - 1),
            ):
                if (
                    within
                    and i + d not in seen
                    and uv[0] in stack[i]
                    and uv[1] in stack[i + d]
                ):
                    seen.add(i + d)
                    todo.append(i + d)
        return 0

    def place():
        if len(stack) == n:
            return connected()
        ans = 0
        for j, z in enumerate(t):
            if z:
                t[j] -= 1
                stack.append(types[j])
                ans += place()
                t[j] += 1
                stack.pop()
        return ans

    return place()
