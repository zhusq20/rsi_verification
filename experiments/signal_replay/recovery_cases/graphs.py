"""Directed, interval, and tree families with independent control algorithms."""

from collections import Counter, deque
from itertools import combinations
from random import Random
from .numbers import line, matrix, out


def explicit_shortest(n, cliques):
    d = [[10**30] * (n + 1) for _ in range(n + 1)]
    for i in range(1, n + 1):
        d[i][i] = 0
    for left, r, c in cliques:
        for i, j in combinations(range(left, r + 1), 2):
            d[i][j] = d[j][i] = min(c, d[i][j])
    for k in range(1, n + 1):
        for i in range(1, n + 1):
            for j in range(1, n + 1):
                d[i][j] = min(d[i][j], d[i][k] + d[k][j])
    return d[1][n] if d[1][n] < 10**30 else -1


def intervals():
    rng = Random(2457)
    small = [
        (
            "overlap",
            11,
            [(5, 11, 21), (1, 6, 10), (3, 10, 7), (4, 9, 3), (6, 8, 1), (8, 11, 6)],
        ),
        ("parallel", 12, [(1, 12, 58), (1, 5, 26), (1, 5, 3), (5, 12, 8), (1, 12, 44)]),
        ("gap", 17, [(1, 9, 14), (10, 17, 17), (2, 6, 3)]),
    ]
    for i in range(3):
        content = [
            (*sorted(rng.sample(range(1, 26), 2)), rng.randint(1, 100))
            for _ in range(35)
        ]
        small.append((f"random-{i}", 25, content))
    for name, n, p in small:
        yield name, line((n, len(p))) + matrix(p), out(explicit_shortest(n, p))
    n = 100000
    # In the final family the intervals are consecutive cliques touching
    # their neighbors at one point. A path must pay for each of them.
    z = list(range(1, n, 3333))
    if z[-1] != n:
        z.append(n)
    seg = [(left, r, 10**9 - i) for i, (left, r) in enumerate(zip(z, z[1:]))]
    for label, p, y in (
        ("direct", [(1, n, 93112289)], 93112289),
        ("two", [(1, 50101, 10**9), (50044, n, 999999999)], 1999999999),
        ("overlapping", [(1, 99999, 45), (2, n, 74), (1, n, 136), (1, 99, 8)], 82),
        ("missing", [(1, 51001, 1), (51002, n, 1)], -1),
        ("chain", [(j, j + 1, 10**9) for j in range(1, n)], (n - 1) * 10**9),
        ("chain-cliques", seg, sum(t[-1] for t in seg)),
    ):
        assert 1 <= len(p) <= 10**5 and all(
            1 <= left < r <= n and 1 <= c <= 10**9 for left, r, c in p
        )
        yield label, line((n, len(p))) + matrix(p), out(y)


def components(n, edges):
    reach = [1 << i for i in range(n)]
    for u, v in edges:
        reach[u - 1] |= 1 << (v - 1)
    for j in range(n):
        for i in range(n):
            if (reach[i] >> j) & 1:
                reach[i] |= reach[j]
    return len(set(reach))


def reverse_small(n, edges):
    base = components(n, edges)
    out = []
    for i, (a, b) in enumerate(edges):
        after = components(n, edges[:i] + [(b, a)] + edges[i + 1 :])
        out.append("same" if after == base else "diff")
    return out


def reversal():
    rng = Random(2658)
    for j in range(4):
        n = 8 + j
        edges = rng.sample(
            [(x, y) for x in range(1, n + 1) for y in range(1, n + 1) if x != y],
            12 + 6 * j,
        )
        yield (
            f"mixed-{j}",
            line((n, len(edges))) + matrix(edges),
            "\n".join(reverse_small(n, edges)) + "\n",
        )
    # A transitive tournament has an alternate path precisely when
    # the two vertices are separated by a third one in the linear order.
    edges = list(combinations(range(1, 601), 2))
    rng.shuffle(edges)
    assert len(edges) == 179700
    yield (
        "tournament",
        line((600, len(edges))) + matrix(edges),
        "".join("same\n" if v - u == 1 else "diff\n" for u, v in edges),
    )
    n = 1000
    chain = [(i, i + 1) for i in range(1, n)]
    yield "chain", line((n, n - 1)) + matrix(chain), "same\n" * (n - 1)
    yield "cycle", line((n, n)) + matrix(chain + [(n, 1)]), "diff\n" * n


def regions(n, edges):
    ids = list(range(n + 1))

    def root(i):
        while i != ids[i]:
            ids[i] = ids[ids[i]]
            i = ids[i]
        return i

    for i, j in edges:
        a, b = root(i), root(j)
        if a != b:
            ids[b] = a
    return [root(i) for i in range(1, n + 1)]


def transport():
    rng = Random(3385)
    small = list(combinations(range(1, 22), 2))
    n = 100001
    chain = [(i, i + 1) for i in range(1, n)]
    star = [(1, i) for i in range(2, n + 1)]
    pairs = [(i, i + 1) for i in range(1, 200001, 2)]
    parity = [(i, i + 100000) for i in range(1, 100001)]
    for name, n, a, b in (
        (
            "two-groups",
            11,
            [(1, 5), (2, 4), (5, 11), (3, 7), (3, 8)],
            [(1, 2), (4, 5), (7, 8), (5, 11)],
        ),
        ("medium", 21, rng.sample(small, 17), rng.sample(small, 15)),
        ("connected", 100001, chain, star),
        ("same", 200000, pairs, pairs),
        ("cross", 200000, pairs, parity),
        ("many-singletons", 200000, chain, [(1, 2), (5, 6), (4, 9), (7, 101000)]),
    ):
        assert 2 <= n <= 200000
        for g in (a, b):
            assert 1 <= len(g) == len(set(g)) <= 100000 and all(
                1 <= u < v <= n for u, v in g
            )
        components = list(zip(regions(n, a), regions(n, b), strict=True))
        sizes = Counter(components)
        yield (
            name,
            line((n, len(a), len(b))) + matrix(a) + matrix(b),
            line([sizes[t] for t in components]),
        )


def paths_even():
    n = 100000
    cycle = [(i, i + 1) for i in range(1, n)] + [(n, 1)]
    for name, n, p in (
        ("triangle", 13, [(8, 1), (1, 9), (9, 8)]),
        ("twice", 9, [(1, 2), (2, 1), (9, 7), (9, 7)]),
        ("odd-end", 9, [(1, 2), (2, 1), (9, 7), (9, 6)]),
        ("star-even", n, [(1, i) for i in range(2, 50002)] * 2),
        ("near-cycle", n, cycle[:-1]),
        ("cycle", n, cycle),
        ("two-vertices", n, [(99999, 1)] * 99999),
    ):
        assert len(p) <= 10**5 and all(
            1 <= i <= n and 1 <= j <= n and i != j for i, j in p
        )
        degree = Counter(q for z in p for q in z)
        value = all(c % 2 == 0 for c in degree.values())
        yield name, line((n, len(p))) + matrix(p), out("YES" if value else "NO")


def three_moves(n, edges, s, t):
    # Construct the graph of legal triples for small instances only.
    near = {}
    for u, v in edges:
        near.setdefault(u, set()).add(v)
    d = {s: 0}
    q = deque([s])
    while q:
        u = q.popleft()
        a = {u}
        for _ in range(3):
            a = {j for i in a for j in near.get(i, ())}
        for v in a:
            if v not in d:
                q.append(v)
                d[v] = d[u] + 1
    return d.get(t, -1)


def hopscotch():
    rng = Random(4514)
    small = [
        ("empty", 89, [], 14, 55),
        ("detour", 7, [(2, 6), (6, 2), (2, 3), (3, 4), (4, 7), (7, 3)], 2, 4),
        ("short", 6, [(2, 3), (3, 4), (2, 4), (3, 1), (1, 5), (5, 6), (6, 4)], 2, 4),
    ]
    for i in range(3):
        a = rng.sample(
            [(i, j) for i in range(1, 30) for j in range(1, 30) if i != j], 45 + i * 14
        )
        small.append(("random-" + str(i), 29, a, 21, 9))
    for name, n, e, s, t in small:
        yield (
            name,
            line((n, len(e))) + matrix(e) + line((s, t)),
            out(three_moves(n, e, s, t)),
        )
    n = 100000
    chain = [(i, i + 1) for i in range(1, n)]
    for name, edges, s, t, answer in (
        ("chain-full", chain, 1, n, 33333),
        ("chain-miss", chain, 2, n, -1),
        ("cycle", chain + [(n, 1)], 1, 2, 66667),
        ("short-return", chain + [(3, 2)], 1, 2, 1),
    ):
        assert len(set(edges)) == len(edges) <= 100000 and all(a != b for a, b in edges)
        yield name, line((n, len(edges))) + matrix(edges) + line((s, t)), out(answer)
