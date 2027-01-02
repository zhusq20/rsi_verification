"""Small checks on grids and sequences, part 7."""

from functools import lru_cache
from itertools import product
from . import task, limit, lines, ints, arrays, cases, draw


@task(
    1587,
    "Count all values adjustable to each nearby integer target.",
    arrays([draw(i + 1587).choices(range(11), k=i) for i in range(1, 16)]),
)
def adjust(x):
    from collections import Counter

    a = ints(x)[1:]
    return max(Counter(j + d for j in a for d in [-1, 0, 1]).values())


@task(
    1615,
    "Use cross products for turns and dot products for the three collinear cases.",
    [
        lines(
            [0, 0, a, b],
            6,
            *draw(16000 + 101 * a + b).sample(
                [(-a, -b), (a, b), (0, 0), (2 * a, 2 * b), (b, -a), (-b, a)], 6
            ),
        )
        for a, b in product([-2, 0, 3], [1, 4, -1, -2])
    ],
)
def turns(x):
    (a, b, c, d), _, *qs = map(ints, x.splitlines())
    u = c - a
    v = d - b
    ans = []
    for i, j in qs:
        cross = u * (j - b) - v * (i - a)
        dot = u * (i - a) + v * (j - b)
        ans.append(
            "CLOCKWISE"
            if cross < 0
            else "COUNTER_CLOCKWISE"
            if cross > 0
            else "ONLINE_BACK"
            if dot < 0
            else "ONLINE_FRONT"
            if dot > u * u + v * v
            else "ON_SEGMENT"
        )
    return ans


def ribbons():
    r = draw(1679)
    for i in range(15):
        n = 4 + 2 * (i % 4)
        yield lines(n, *[(u, r.randrange(1, u)) for u in range(2, n + 1)])


@task(
    1679,
    "Enumerate perfect matchings and take the union of the unique tree paths of all pairs.",
    ribbons(),
)
def ties(x):
    (n,), *edges = map(ints, x.splitlines())
    limit(n <= 12)
    adj = [[] for _ in range(n + 1)]
    for i, (a, b) in enumerate(edges):
        adj[a].append((b, 1 << i))
        adj[b].append((a, 1 << i))
    masks = {}
    for u in range(1, n + 1):
        todo = [(u, 0, 0)]
        for a, p, m in todo:
            masks[u, a] = m
            todo.extend((b, a, m | bit) for b, bit in adj[a] if b != p)

    def count(left, m):
        if not left:
            return int(m.bit_count() == n - 1)
        return sum(
            count(left[1:i] + left[i + 1 :], m | masks[left[0], left[i]])
            for i in range(1, len(left))
        )

    return count(tuple(range(1, n + 1)), 0) % 1000000007


def rooks():
    r = draw(1686)
    for i in range(15):
        n = 2 + i % 6
        yield lines(n, *zip(r.sample(range(1, 16), n), r.sample(range(1, 17), n)))


@task(
    1686,
    "Explore all capture orders. A rook is reachable from a safe cell exactly when neither coordinate is blocked on the way.",
    rooks(),
)
def king(x):
    (n,), *a = map(ints, x.splitlines())
    limit(n <= 10)

    @lru_cache(None)
    def solve(i, remain):
        p, q = a[i]
        best = (0, 0)
        for j in remain:
            u, v = a[j]
            if any(
                min(p, u) < a[k][0] < max(p, u) or min(q, v) < a[k][1] < max(q, v)
                for k in remain
            ):
                continue
            count, cost = solve(j, remain - {j})
            best = min(best, (count - 1, cost + abs(p - u) + abs(q - v) - 1))
        return best

    return [solve(i, frozenset(range(n)) - {i})[1] for i in range(n)]


def stones():
    r = draw(1697)
    for i in range(16):
        n = i % 4 + 2
        m = i % 3 + 2
        inside = list(product(range(n), range(m)))[1:-1]
        h = r.sample(inside, i % (len(inside) + 1))
        yield lines((n, m, len(h)), *h)


@task(
    1697,
    "Try the original grid and every single added obstacle. Blocking both start neighbors suffices.",
    stones(),
)
def rocks(x):
    (n, m, k), *walls = map(ints, x.splitlines())
    limit(n * m <= 100)
    blocked = set(map(tuple, walls))

    def path(more):
        seen = {(0, 0)}
        todo = list(seen)
        for a, b in todo:
            for i, j in [(a + 1, b), (a - 1, b), (a, b + 1), (a, b - 1)]:
                if (
                    0 <= i < n
                    and 0 <= j < m
                    and (i, j) not in seen
                    and (i, j) not in blocked
                    and (i, j) != more
                ):
                    todo.append((i, j))
                    seen.add((i, j))
        return (n - 1, m - 1) in seen

    if not path(None):
        return 0
    if any(not path(t) for t in list(product(range(n), range(m)))[1:-1]):
        return 1
    return 2


def item_cases():
    r = draw(1703)
    for i in range(15):
        n = i % 5 + 1
        m = i % 3 + 4
        hall = list(product(range(1, n + 1), range(1, m + 1)))
        cells = r.sample(hall, r.randint(1, n * m))
        yield lines((n, m, len(cells)), *[(a, b, r.randint(1, 10)) for a, b in cells])


@task(
    1703,
    "Enumerate horizontal runs in successive rows, collecting up to the three most valuable items per run.",
    item_cases(),
)
def items(x):
    (n, m, k), *rows = map(ints, x.splitlines())
    limit(m <= 25 and n <= 40)
    gain = {(i, j): w for i, j, w in rows}

    @lru_cache(None)
    def solve(i, start):
        return max(
            sum(
                sorted(
                    [gain.get((i, k), 0) for k in range(start, j + 1)], reverse=True
                )[:3]
            )
            + (solve(i + 1, j) if i < n else 0)
            for j in range(start, m + 1)
        )

    return solve(1, 1)


def missing():
    r = draw(1723)
    for i in range(16):
        n = 1 + i % 4
        a = r.sample(range(1, 2 * n + 1), 2 * n)
        for j in r.sample(range(2 * n), r.randint(0, min(2 * n, 6))):
            a[j] = -1
        yield lines(n, a)


@task(
    1723,
    "Fill the missing numbers by all permutations and count distinct sequences of pair minima.",
    missing(),
)
def lows(x):
    from itertools import permutations

    n, *a = ints(x)
    limit(a.count(-1) <= 8 and n <= 14)
    gone = sorted(set(range(1, 2 * n + 1)) - set(a))
    ans = set()
    for p in permutations(gone):
        it = iter(p)
        b = [u if u != -1 else next(it) for u in a]
        ans.add(tuple(map(min, b[::2], b[1::2])))
    return len(ans)


@task(
    1726,
    "Parse only the grammar of negation, intersection and union. Use disjoint-variable truth counts.",
    cases(
        "x1",
        "~x1",
        "x2|x1",
        "x1&x2",
        "x1|~x2&x3",
        "~(x1|x2)&x3",
        "~(x1&x2)|x3",
        "~x3&~~x2|x1",
        "(x1|x2)&(x3|x4)",
        "x2|x3|x4|x1",
        "x2&x1&x4&x3",
        "~(x3|x2)&(x1|x4)&x5",
        "~(x1&x2&x3&x4)",
    ),
)
def truth(x):
    import ast

    limit(len(x) < 500)

    def solve(t):
        if isinstance(t, ast.Name):
            return 1, 1
        if isinstance(t, ast.UnaryOp) and isinstance(t.op, ast.Invert):
            return solve(t.operand)[::-1]
        assert isinstance(t, ast.BinOp)
        a, b = solve(t.left)
        c, d = solve(t.right)
        if isinstance(t.op, ast.BitAnd):
            return a * c, a * d + b * c + b * d
        assert isinstance(t.op, ast.BitOr)
        return a * c + a * d + b * c, b * d

    return solve(ast.parse(x.strip(), mode="eval").body)[0] % 1000000007
