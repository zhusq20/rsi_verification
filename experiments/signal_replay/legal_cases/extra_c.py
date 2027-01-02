"""Legal instances for matches with other public examples, set C."""

from collections import deque
from functools import lru_cache
from itertools import combinations, product
import random
from . import lines, ints, record


def spheres():
    for j in range(1, 11):
        objects = [
            (i * 30 - 30, 0, 0, 1 + (i + j) % 5, 2 + i * j) for i in range(j % 4)
        ]
        probes = [
            (-100, 0, 0, 100, 0, 0),
            (-100, j, 0, 100, j, 0),
            (-100, 0, 0, -50, 0, 0),
            (0, 100, 0, 0, -100, 0),
        ]
        yield lines((len(objects), 4), *objects, *probes)


@record(
    2642,
    "Use exact dot products to check whether each segment reaches the closed ball. Include tangency.",
    spheres(),
)
def balls(x):
    head, *rows = x.splitlines()
    n, q = ints(head)
    shapes = list(map(ints, rows[:n]))
    costs = []
    for s in rows[n:]:
        v = ints(s)
        a, b = v[:3], v[3:]
        u = [j - i for i, j in zip(a, b)]
        size = sum(z * z for z in u)
        assert size > 0
        cost = 0
        for obj in shapes:
            p = obj[:3]
            r, weight = obj[-2:]
            assert all(sum((i - j) ** 2 for i, j in zip(p, v)) > r * r for v in (a, b))
            side = [j - i for i, j in zip(a, p)]
            projection = sum(i * j for i, j in zip(u, side))
            if (
                0 <= projection <= size
                and (sum(i * i for i in side) - r * r) * size <= projection**2
            ):
                cost += weight
        costs.append(cost)
    assert len(costs) == q
    return lines(*costs)


def museum_rows():
    rng = random.Random(2705)
    for n in [1, 2, 3, 4, 5, 6, 7, 8, 3, 4, 5]:
        coords = rng.sample(list(product(range(1, 9), repeat=2)), n)
        items = [(a, b, rng.randint(1, 24)) for a, b in coords]
        rules = [(c, rng.randint(1, 8), rng.randint(0, n - 1)) for c in "LRDU"]
        yield lines(n, *items, len(rules), *rules)


@record(
    2705, "Enumerate all subsets and check every directional count cap.", museum_rows()
)
def jewels(x):
    n, *rows = x.splitlines()
    n = int(n)
    if n > 15:
        raise NotImplementedError
    items = list(map(ints, rows[:n]))

    def fits(subset):
        for r in rows[n + 1 :]:
            t, a, b = r.split()
            a, b = int(a), int(b)
            if (
                sum(
                    {"L": x <= a, "R": x >= a, "D": y <= a, "U": y >= a}[t]
                    for x, y, _ in subset
                )
                > b
            ):
                return False
        return True

    return max(
        sum(v for x, y, v in g)
        for k in range(n + 1)
        for g in combinations(items, k)
        if fits(g)
    )


def boards():
    rng = random.Random(2748)
    for h, w in [
        (1, 1),
        (1, 2),
        (2, 1),
        (3, 3),
        (2, 4),
        (4, 3),
        (4, 4),
        (5, 6),
        (6, 4),
        (3, 7),
    ]:
        yield lines(
            (h, w), *["".join(rng.choice("#.") for i in range(w)) for j in range(h)]
        )
    yield lines((4, 3), "###", "###", "...", "###")


@record(
    2748,
    "Traverse alternating-color connected components. Two malformed public grids were skipped. See https://atcoder.jp/contests/aising2019/tasks/aising2019_c?lang=en .",
    boards(),
)
def alternating(x):
    header, *rows = x.splitlines()
    h, w = ints(header)
    if len(rows) != h or any(len(t) != w for t in rows):
        raise NotImplementedError
    assert all(set(t) <= {"#", "."} for t in rows)
    seen = set()
    total = 0
    for root in product(range(h), range(w)):
        if root in seen:
            continue
        stack = [root]
        seen.add(root)
        white = 0
        black = 0
        while stack:
            i, j = stack.pop()
            if rows[i][j] == "#":
                black += 1
            else:
                white += 1
            for p, q in [(i - 1, j), (i + 1, j), (i, j - 1), (i, j + 1)]:
                if (
                    0 <= p < h
                    and 0 <= q < w
                    and rows[p][q] != rows[i][j]
                    and (p, q) not in seen
                ):
                    seen.add((p, q))
                    stack.append((p, q))
        total += white * black
    return total


def trees(seed):
    rng = random.Random(seed)
    for n in [2, 3, 4, 5, 6, 7, 8, 9, 10, 8, 6, 7]:
        base = 0 if seed == 3066 else 1
        order = rng.sample(range(base, base + n), n)
        edges = [(order[i], rng.choice(order[:i])) for i in range(1, n)]
        head = (n, order[0], order[-1]) if seed == 3192 else n
        yield lines(head, *edges)
    if seed in (3066, 3180, 2944):
        yield lines(6, *[(base, i) for i in range(base + 1, base + 6)])


def graph(n, edges, base=1):
    adj = [[] for _ in range(n)]
    for s in edges:
        i, j = ints(s)
        i -= base
        j -= base
        adj[i].append(j)
        adj[j].append(i)
    assert len(edges) == n - 1
    return adj


def distances(adj):
    dist = []
    for i in range(len(adj)):
        row = {i: 0}
        q = deque([i])
        while q:
            a = q.popleft()
            for j in adj[a]:
                if j not in row:
                    row[j] = row[a] + 1
                    q.append(j)
        assert len(row) == len(adj)
        dist.append(row)
    return dist


@record(
    2944,
    "A vertex interval induces a forest. Count vertices minus internal edges on every interval.",
    trees(2944),
)
def intervals(x):
    n, *rows = x.splitlines()
    n = int(n)
    if n > 90:
        raise NotImplementedError
    e = list(map(ints, rows))
    return sum(
        r - left + 1 - sum(left <= u <= r and left <= v <= r for u, v in e)
        for left in range(1, n + 1)
        for r in range(left, n + 1)
    )


@record(
    2964,
    "Check every substring as a base-ten integer including prefixes of zeros.",
    (
        lines((len(s), p), s)
        for s, p in [
            ("0", 3),
            ("123", 2),
            ("1010", 5),
            ("000", 7),
            ("12843", 7),
            ("006", 3),
            ("56011", 11),
            ("51234", 17),
            ("222", 2),
            ("9909", 13),
            ("7010009", 7),
        ]
    ),
)
def divisible(x):
    n, p, s = x.split()
    if int(n) > 200:
        raise NotImplementedError
    assert len(s) == int(n)
    return sum(int(s[i:j]) % int(p) == 0 for i, j in combinations(range(len(s) + 1), 2))


@record(
    3066,
    "Enumerate antenna subsets in increasing size and compare all distance vectors.",
    trees(3066),
)
def antennas(x):
    n, *rows = x.splitlines()
    n = int(n)
    if n > 15:
        raise NotImplementedError
    d = distances(graph(n, rows, 0))
    for k in range(1, n + 1):
        for g in combinations(range(n), k):
            if len({tuple(d[i][j] for i in g) for j in range(n)}) == n:
                return k
    raise AssertionError


@record(
    3179,
    "Breadth-first search over permutations reached with adjacent swaps, stopping at a palindrome.",
    (
        lines(v)
        for v in [
            "aa",
            "ab",
            "abab",
            "aabb",
            "abba",
            "aaccbb",
            "abcabc",
            "abcddcba",
            "abcdea",
            "aabbbbaa",
            "acbabc",
            "abdcabdc",
        ]
    ),
)
def palindrome(x):
    s = x.strip()
    assert len(s) % 2 == 0
    if len(s) > 8:
        raise NotImplementedError
    seen = {s}
    q = deque([(s, 0)])
    while q:
        a, k = q.popleft()
        if a == a[::-1]:
            return k
        for i in range(len(a) - 1):
            b = a[:i] + a[i + 1] + a[i] + a[i + 2 :]
            if b not in seen:
                seen.add(b)
                q.append((b, k + 1))
    return -1


@record(
    3180,
    "Solve the game on occupied vertex sets. Co-located coins always move together.",
    trees(3180),
)
def coins(x):
    n, *rows = x.splitlines()
    n = int(n)
    if n > 17:
        raise NotImplementedError
    adj = graph(n, rows)
    d = distances(adj)

    @lru_cache(None)
    def win(occupied):
        for v in occupied:
            moved = frozenset(
                min(adj[u], key=lambda t: d[v][t]) for u in occupied if u != v
            )
            assert len(moved) < len(occupied)
            if not win(moved):
                return True
        return False

    return "First" if win(frozenset(range(n))) else "Second"


@record(
    3192,
    "Compute the minimum number of chaser moves sufficient for capture against every evader move.",
    trees(3192),
)
def tag(x):
    header, *rows = x.splitlines()
    n, u, v = ints(header)
    if n > 50:
        raise NotImplementedError
    adj = graph(n, rows)

    @lru_cache(None)
    def forced(a, b, t):
        if a == b:
            return True
        return all(
            i == b or (t > 0 and any(forced(i, j, t - 1) for j in adj[b]))
            for i in adj[a]
        )

    return next(k for k in range(n + 1) if forced(u - 1, v - 1, k))
