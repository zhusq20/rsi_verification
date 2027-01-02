"""Enumerate move sequences and finite word sets."""

from functools import lru_cache, reduce
from itertools import product
from operator import xor
from . import task, limit, lines, ints, draw, arrays, cases


@task(
    3806,
    "Search the game tree, ignoring moves which immediately lose by making the xor zero.",
    [
        lines(len(a), *a)
        for a in [
            [1],
            [2],
            [9],
            [2, 2],
            [1, 2],
            [2, 3],
            [1, 1, 1],
            [1, 2, 3],
            [1, 1, 2],
            [2, 2, 2],
            [1, 4, 5],
            [2, 5, 6],
            [1, 1, 1, 1],
            [1, 3, 2, 4],
            [1, 2, 3, 4, 5],
            [3, 3, 5, 5],
        ]
    ],
)
def safe_moves(x):
    n, *a = ints(x)
    limit(sum(a) <= 23)

    @lru_cache(None)
    def win(s):
        z = reduce(xor, s, 0)
        return any(
            (z ^ v ^ u) != 0 and not win(tuple(sorted(s[:i] + (u,) + s[i + 1 :])))
            for i, v in enumerate(s)
            for u in range(v)
        )

    return "Alice" if win(tuple(sorted(a))) else "Bob"


def cards():
    r = draw(3816)
    for j in range(16):
        yield r.choices([0, 1, 2, 3, 9, 10**9], k=2 + j // 2)


@task(
    3816,
    "Try every legal middle deletion and recurse on the new stack.",
    arrays(cards()),
)
def stack(x):
    n, *a = ints(x)
    limit(n <= 10)

    @lru_cache(None)
    def best(s):
        if len(s) == 2:
            return sum(s)
        return min(
            best(s[: i - 1] + (s[i - 1] + s[i], s[i + 1] + s[i]) + s[i + 2 :])
            for i in range(1, len(s) - 1)
        )

    return best(tuple(a))


@task(
    3880,
    "Search multiset permutations lexicographically. Reject a prefix once its oldest uncovered entry cannot belong to a future valid window.",
    arrays(
        [
            [1],
            [4],
            [1, 1],
            [1, 2],
            [2, 1],
            [1, 3],
            [2, 2],
            [3, 2],
            [2, 3],
            [2, 4],
            [1, 1, 1],
            [1, 2, 2],
            [3, 2, 2],
            [2, 3, 2],
            [2, 1, 3],
            [1, 2, 2, 2],
            [2, 2, 2, 2],
            [2, 2, 2, 3],
        ]
    ),
)
def windows(x):
    k, *a = ints(x)
    limit(sum(a) <= 10)
    n = sum(a)

    def solve(p, covered):
        if len(p) == n:
            return p if covered == n else None
        for i, z in enumerate(a):
            if not z:
                continue
            q = p + [i + 1]
            h = len(q) if len(set(q[-k:])) == k else covered
            if len(q) - h >= k:
                continue
            a[i] -= 1
            v = solve(q, h)
            a[i] += 1
            if v:
                return v
        return None

    return solve([], 0) or -1


@task(
    3883,
    "Enumerate all ternary strings. Check every nonempty interval against the forbidden sum.",
    cases(*[(n, k) for n in range(1, 7) for k in (1, n, 2 * n)]),
)
def bad_sum(x):
    n, k = ints(x)
    limit(n <= 9)
    return (
        sum(
            all(sum(p[i:j]) != k for j in range(1, n + 1) for i in range(j))
            for p in product(range(3), repeat=n)
        )
        % 998244353
    )


def colored_graphs():
    r = draw(3983)
    for j in range(16):
        n = 2 + j // 2
        e = [(r.randrange(1, i), i) for i in range(2, n + 1)]
        e.extend(
            (i, v)
            for i in range(1, n + 1)
            for v in range(i + 1, n + 1)
            if (i, v) not in e and r.random() < 0.2
        )
        d = (
            [r.randint(1, 4) for _ in range(n)]
            if j % 2
            else [r.choice((1, 2, 10**9))] * n
        )
        yield lines((n, len(e)), d, *e)


@task(
    3983,
    "Enumerate colorings with a lower or equal opposite neighbor at each vertex. Validate any output by shortest paths, or certify impossibility from a strict local minimum.",
    colored_graphs(),
)
def colors(x):
    n, m, *a = ints(x)
    d = a[:n]
    edges = [(i - 1, j - 1) for i, j in zip(a[n::2], a[n + 1 :: 2])]
    limit(n <= 12)
    for s in product("WB", repeat=n):
        ok = set()
        for i, j in edges:
            if s[i] == s[j]:
                continue
            if d[i] >= d[j]:
                ok.add(i)
            if d[i] <= d[j]:
                ok.add(j)
        if len(ok) == n:
            return ["".join(s), *[max(d[i], d[j]) for i, j in edges]]
    return -1


def forests():
    r = draw(4005)
    for n in range(2, 17):
        yield lines(
            n,
            r.choices(range(1, n + 1), k=n),
            *[(r.randrange(1, i), i) for i in range(2, n + 1)],
        )


@task(
    4005,
    "Enumerate all paths including singletons. Count each color once on each unordered path.",
    forests(),
)
def treecolors(x):
    n, *a = ints(x)
    limit(n <= 100)
    g = [[] for _ in range(n)]
    for i, j in zip(a[n::2], a[n + 1 :: 2]):
        g[i - 1].append(j - 1)
        g[j - 1].append(i - 1)
    y = [0] * n
    for i in range(n):
        todo = [[i]]
        while todo:
            p = todo.pop()
            if p[-1] >= i:
                for v in {a[u] for u in p}:
                    y[v - 1] += 1
            todo.extend(p + [v] for v in g[p[-1]] if v not in p)
    return y


def prefixes():
    r = draw(4030)
    for j in range(16):
        n = j // 2 + 1
        yield lines(
            n, *[(r.choice([0, 1, 2, 8, 10**9]), r.randint(1, 10)) for _ in range(n)]
        )


@task(
    4030,
    "Enumerate feasible cumulative counts from the last entry to the first. Sum of divisors bounds the minimum total.",
    prefixes(),
)
def pushes(x):
    n, *a = ints(x)
    bound = sum(a[1::2])
    limit(bound < 2000)
    possible = {0}
    for v, b in reversed(list(zip(a[::2], a[1::2]))):
        possible = {
            k
            for k in range(bound + 1)
            if (k + v) % b == 0 and any(u <= k for u in possible)
        }
    return min(possible)


@task(
    4044,
    "Choose every n-edge set, check the exact degrees and directly search for connectivity.",
    arrays(
        [
            [2, 2, 2],
            [2, 2, 2, 2],
            [1, 1, 3, 3],
            [3, 1, 2, 2],
            [1, 4, 1, 2, 2],
            [1, 1, 4, 3, 1],
            [2] * 5,
            [3, 2, 1, 1, 3],
            [1, 3, 3, 2, 1],
            [5, 1, 1, 1, 2, 2],
            [2] * 6,
            [1, 1, 2, 3, 3, 2],
            [1, 1, 1, 4, 3, 2],
            [2, 3, 1, 2, 1, 3],
            [1, 1, 2, 4, 2, 2],
        ]
    ),
)
def graphs_with_degrees(x):
    from itertools import combinations

    n, *a = ints(x)
    limit(n <= 6)
    total = 0
    for e in combinations(combinations(range(n), 2), n):
        degrees = [0] * n
        for i, j in e:
            degrees[i] += 1
            degrees[j] += 1
        if degrees != a:
            continue
        seen = {0}
        for _ in range(n):
            for i, j in e:
                if i in seen or j in seen:
                    seen.update([i, j])
        total += len(seen) == n
    return total % 1000000007
