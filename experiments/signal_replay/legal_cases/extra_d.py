"""Small independent checks for the last 16 tasks with extra public examples."""

from collections import Counter, deque
from functools import lru_cache
from itertools import combinations, product
import math
import random
from . import lines, ints, record


def schedules():
    rng = random.Random(3199)
    for i in range(1, 14):
        channels = i % 4 + 1
        shows = []
        for c in range(1, channels + 1):
            start = rng.randint(1, 4)
            for _ in range(rng.randint(1, 3)):
                end = start + rng.randint(1, 4)
                shows.append((start, end, c))
                start = end + rng.randint(0, 1)
        rng.shuffle(shows)
        yield lines((len(shows), channels), *shows)


@record(
    3199,
    "Scan all integer endpoints and count distinct active channels. A change of channel requires a half-unit lead.",
    schedules(),
)
def tv(x):
    header, *rows = x.splitlines()
    shows = [ints(t) for t in rows]
    return max(
        len({c for a, b, c in shows if a <= point <= b})
        for row in shows
        for point in row[:2]
    )


@record(
    3213,
    "The common positive product must be a multiple of the LCM. Use unbounded integer arithmetic.",
    (
        lines(len(a), a)
        for a in [
            (1,),
            (10,),
            (2, 2),
            (1, 2),
            (1, 1, 1, 2),
            (10, 12, 15),
            (6, 9, 27, 18),
            (2, 16, 32, 16, 8),
            (77, 49, 11),
            (23, 61, 11, 29, 37, 67, 17),
            (1000000, 1, 1000000),
            (999983, 999979, 999961, 10),
        ]
    ),
)
def common(x):
    n, *a = ints(x)
    assert n == len(a)
    z = math.lcm(*a)
    return sum(z // t for t in a) % 1000000007


@record(
    3242,
    "Give everyone one ball and put the surplus on one person. For a singleton the two extrema coincide.",
    (
        lines((n, k))
        for n, k in [
            (1, 1),
            (2, 2),
            (2, 1),
            (5, 2),
            (5, 3),
            (7, 1),
            (10, 10),
            (99, 2),
            (100, 1),
            (100, 99),
            (100, 100),
            (88, 35),
        ]
    ),
)
def distribute(x):
    n, k = ints(x)
    return n - k if k > 1 else 0


@lru_cache(None)
def game(n):
    from case_audit import solve

    return solve(n)


@record(
    3360,
    "Retrograde win, loss and draw analysis over both turn orders. See case_audit.py.",
    (
        lines((n, a, b))
        for n, a, b in [
            (3, 1, 2),
            (3, 1, 3),
            (4, 2, 3),
            (5, 1, 5),
            (5, 3, 5),
            (6, 2, 6),
            (7, 4, 6),
            (8, 2, 7),
            (9, 2, 8),
            (10, 9, 10),
            (12, 2, 11),
            (13, 2, 12),
            (15, 7, 11),
            (100, 1, 100),
        ]
    ),
)
def board(x):
    n, a, b = ints(x)
    assert 1 <= a < b <= n <= 100
    return game(n)[a, b]


def roads():
    rng = random.Random(3385)
    for n in [2, 3, 4, 5, 5, 6, 6, 7, 7, 7, 8, 9]:
        pairs = list(combinations(range(1, n + 1), 2))
        a, b = [
            rng.sample(pairs, rng.randint(1, min(2 * n, len(pairs)))) for _ in range(2)
        ]
        yield lines((n, len(a), len(b)), *a, *b)


@record(
    3385,
    "Intersect the two sets of reachable vertices after independent searches from every city.",
    roads(),
)
def intersection(x):
    head, *rows = x.splitlines()
    n, k, rails = ints(head)
    assert k + rails == len(rows)
    if n > 100:
        raise NotImplementedError

    def component(i, edges):
        seen = {i}
        q = [i]
        while q:
            u = q.pop()
            for a, b in edges:
                if u in (a, b) and a + b - u not in seen:
                    seen.add(a + b - u)
                    q.append(a + b - u)
        return seen

    e = list(map(ints, rows))
    return [len(component(i, e[:k]) & component(i, e[k:])) for i in range(1, n + 1)]


def ball_rows():
    rng = random.Random(3553)
    for n, m in [
        (1, 2),
        (2, 2),
        (2, 2),
        (2, 3),
        (2, 4),
        (3, 3),
        (3, 3),
        (3, 4),
        (3, 4),
        (3, 4),
        (4, 4),
        (4, 4),
        (4, 5),
        (5, 5),
    ]:
        goals = list(range(1, n + 1)) + [rng.randint(1, n) for _ in range(m - n)]
        rng.shuffle(goals)
        yield lines((n, m), *((rng.randint(1, n), g, rng.randint(1, 2)) for g in goals))


@record(
    3553,
    "Breadth-first search over all placements with separate remaining move budgets.",
    ball_rows(),
)
def boxes(x):
    head, *rows = x.splitlines()
    n, m = ints(head)
    start, goal, counts = zip(*(ints(t) for t in rows))
    assert len(goal) == m and set(goal) == set(range(1, n + 1))
    if m > 6 or max(counts) > 2:
        raise NotImplementedError
    q = deque([(start, counts, 0)])
    seen = {(start, counts)}
    while q:
        pos, left, steps = q.popleft()
        if pos == goal:
            return steps
        for i, v in enumerate(pos):
            if pos.count(v) < 2 or not left[i]:
                continue
            newleft = left[:i] + (left[i] - 1,) + left[i + 1 :]
            for u in range(1, n + 1):
                if u == v:
                    continue
                newpos = pos[:i] + (u,) + pos[i + 1 :]
                if (newpos, newleft) not in seen:
                    seen.add((newpos, newleft))
                    q.append((newpos, newleft, steps + 1))
    return -1


def path_rows():
    rng = random.Random(3587)
    for h, w in [
        (2, 2),
        (2, 3),
        (2, 4),
        (4, 2),
        (3, 5),
        (4, 4),
        (5, 5),
        (6, 7),
        (7, 3),
        (8, 4),
        (7, 10),
        (20, 23),
        (30, 33),
    ]:
        options = list(product(range(1, h + 1), range(1, w + 1)))[1:-1]
        obstacles = rng.sample(options, rng.randint(1, min(h + w, len(options))))
        yield lines((h, w, len(obstacles)), *obstacles)


@record(
    3587,
    "Tabulate path counts at all grid cells, treating blocked cells as zero.",
    path_rows(),
)
def paths(x):
    head, *rows = x.splitlines()
    h, w, n = ints(head)
    walls = {tuple(ints(t)) for t in rows}
    assert n == len(walls) and (1, 1) not in walls and (h, w) not in walls
    if h * w > 20000:
        raise NotImplementedError
    d = {(0, 1): 1}
    for i, j in product(range(1, h + 1), range(1, w + 1)):
        d[i, j] = 0 if (i, j) in walls else d.get((i - 1, j), 0) + d.get((i, j - 1), 0)
    return d[h, w] % 1000000007


@record(
    3639,
    "Unbounded coin-change dynamic programming on all powers of six and nine.",
    (
        lines(i)
        for i in [
            1,
            2,
            4,
            5,
            6,
            7,
            8,
            9,
            10,
            15,
            36,
            40,
            81,
            85,
            126,
            198,
            219,
            729,
            999,
        ]
    ),
)
def yen(x):
    n = int(x)
    coins = {1}
    for i in [6, 9]:
        v = i
        while v <= n:
            coins.add(v)
            v *= i
    d = [0]
    for k in range(1, n + 1):
        d.append(1 + min(d[k - t] for t in coins if t <= k))
    return d[-1]


def contest_rows():
    rng = random.Random(3677)
    for n in [2, 2, 2, 3, 3, 4, 4, 5, 5, 6, 7, 8]:
        intervals = []
        for i in range(n):
            a = rng.randint(1, 8)
            intervals.append((a, rng.randint(a, 10)))
        yield lines(n, *intervals)


@record(
    3677,
    "Enumerate all non-trivial binary partitions and sum both inclusive intersection lengths.",
    contest_rows(),
)
def contests(x):
    n, *rows = x.splitlines()
    n = int(n)
    if n > 14:
        raise NotImplementedError
    items = list(map(ints, rows))

    def joy(g):
        return max(0, 1 + min(b for a, b in g) - max(a for a, b in g))

    return max(
        joy([k for i, k in enumerate(items) if mask >> i & 1])
        + joy([k for i, k in enumerate(items) if not mask >> i & 1])
        for mask in range(1, 2 ** (n - 1))
    )


def pocket_rows():
    rng = random.Random(3809)
    for k in [1, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 4, 4]:
        counts = [rng.randint(1, 5) for i in range(k)]
        yield lines(k, *[(n, n + rng.randint(0, 6)) for n in counts])


@record(
    3809,
    "Enumerate legal increases and doublings on the whole product game. Terminal states lose.",
    pocket_rows(),
)
def biscuits(x):
    n, *rows = x.splitlines()
    start, cap = zip(*(ints(row) for row in rows))
    if math.prod(b - a + 1 for a, b in zip(start, cap)) > 20000:
        raise NotImplementedError

    @lru_cache(None)
    def win(pos):
        return any(
            not win(pos[:i] + (v,) + pos[i + 1 :])
            for i, t in enumerate(pos)
            for v in {t + 1, t * 2}
            if v <= cap[i]
        )

    return "mo3tthi" if win(start) else "tubuann"


def dungeons():
    for w, h in [(2, 1), (1, 4), (2, 2), (3, 2), (4, 2), (3, 4), (4, 4)]:
        yield lines((w, h, 0), (0, 0), (w - 1, h - 1))
        if w > 1 and h > 1:
            yield lines((w, h, 0), (w - 1, 0), (0, 0))
            yield lines((w, h, 1), (1, 0, 1, h - 1), (0, 0), (w - 1, h - 1))
    yield lines((4, 4, 2), (1, 1, 1, 4), (3, 0, 3, 3), (0, 1), (3, 3))


@record(
    3834,
    "Try deleting each open adjacency in turn. Discard disconnections and compare shortest path lengths.",
    dungeons(),
)
def dungeon(x):
    head, *rows, ent, out = x.splitlines()
    w, h, n = ints(head)
    assert n == len(rows)
    if w * h > 180:
        raise NotImplementedError
    s, t = tuple(ints(ent)), tuple(ints(out))
    blocked = set()
    for row in rows:
        a, b, c, d = ints(row)
        if a == c:
            blocked.update(((a - 1, y), (a, y)) for y in range(min(b, d), max(b, d)))
        else:
            assert b == d
            blocked.update(((z, b - 1), (z, b)) for z in range(min(a, c), max(a, c)))
    edges = [
        ((i, j), (u, v))
        for i, j in product(range(w), range(h))
        for u, v in ((i + 1, j), (i, j + 1))
        if u < w and v < h and ((i, j), (u, v)) not in blocked
    ]

    def dist(skip):
        adj = {z: [] for z in product(range(w), range(h))}
        for e in edges:
            if e != skip:
                p, q = e
                adj[p].append(q)
                adj[q].append(p)
        d = {s: 0}
        q = deque([s])
        while q:
            z = q.popleft()
            if z == t:
                return d[z]
            for nxt in adj[z]:
                if nxt not in d:
                    d[nxt] = d[z] + 1
                    q.append(nxt)
        return -1

    start = dist(None)
    assert start >= 0
    return max([0] + [dist(e) - start for e in edges])


@record(
    3928,
    "The original problem allows multiple outputs. Limit new inputs to a single color, so only one matrix is valid. Report exclusion separately.",
    (
        lines((h, w), 1, h * w)
        for h, w in [
            (1, 2),
            (2, 1),
            (2, 2),
            (2, 3),
            (3, 1),
            (3, 4),
            (4, 4),
            (4, 5),
            (7, 2),
            (5, 7),
            (2, 9),
            (8, 9),
        ]
    ),
)
def color(x):
    h, w, n, *a = ints(x)
    if n != 1:
        raise NotImplementedError
    assert a == [h * w]
    return lines(*([[1] * w] * h))


def card_rows():
    rng = random.Random(4194)
    for n in [1, 2, 3, 4, 4, 5, 5, 6, 7, 8, 9, 10, 11]:
        yield lines((n, rng.randint(1, 5)), [rng.randint(1, 6) for _ in range(n)])
    yield lines((50, 50), [50] * 50)


@record(
    4194,
    "Count subsets by their integer total deviation from the requested mean. Subtract the empty set.",
    card_rows(),
)
def cards(x):
    n, a, *v = ints(x)
    assert n == len(v)
    d = Counter({0: 1})
    for i in v:
        d.update({k + i - a: c for k, c in d.items()})
    return d[0] - 1


def vacant_rows():
    rng = random.Random(4225)
    points = [
        (a, b) for a, b in product(range(1, 6), range(1, 7)) if a % 2 == b // 2 % 2
    ]
    for n in [2, 2, 3, 3, 4, 4, 5, 5, 6, 7, 8, 9, 10, 11]:
        yield lines((n, rng.randint(2, n)), *rng.sample(points, n))


@record(
    4225,
    "Try index combinations in lexicographic order and require squared distance at least four.",
    vacant_rows(),
)
def vacant(x):
    head, *rows = x.splitlines()
    n, k = ints(head)
    pts = list(map(ints, rows))
    assert n == len(pts) and all(a % 2 == b // 2 % 2 for a, b in pts)
    if n > 18:
        raise NotImplementedError
    for t in combinations(range(n), k):
        if all(
            sum((a - b) ** 2 for a, b in zip(pts[i], pts[j])) >= 4
            for i, j in combinations(t, 2)
        ):
            return lines(*(i + 1 for i in t))
    return -1


def palindrome_boards():
    for rows in [
        ("a", "b"),
        ("aa", "aa"),
        ("ab", "ba"),
        ("aba",),
        ("abca",),
        ("abcd",),
        ("abcd", "abcd"),
        ("abba", "baab"),
        ("ab", "ab", "ab"),
        ("aaa", "aba", "aaa"),
        ("abc", "bca", "cab"),
        ("aaaa", "aabb", "aaaa"),
        ("acac", "bdbd", "acac", "bdbd"),
        ("aabbb", "aaabb", "aaabb"),
    ]:
        yield lines((len(rows), len(rows[0])), *rows)


@record(
    4500,
    "Find cell orbits under row and column reversal. Backtrack over the multiset of available letter counts.",
    palindrome_boards(),
)
def rearrange(x):
    head, *rows = x.splitlines()
    h, w = ints(head)
    if h * w > 25:
        raise NotImplementedError
    orbits = set()
    for i, j in product(range(h), range(w)):
        orbits.add(frozenset(product((i, h - 1 - i), (j, w - 1 - j))))
    sizes = sorted(map(len, orbits), reverse=True)

    @lru_cache(None)
    def can(i, counts):
        if i == len(sizes):
            return True
        for j, c in enumerate(counts):
            if c >= sizes[i]:
                other = counts[:j] + (c - sizes[i],) + counts[j + 1 :]
                if can(i + 1, tuple(sorted(other))):
                    return True
        return False

    return "Yes" if can(0, tuple(sorted(Counter("".join(rows)).values()))) else "No"


def hop_rows():
    rng = random.Random(4514)
    for n in [2, 3, 4, 4, 5, 5, 6, 7, 8, 9, 10, 11]:
        h = [(i, j) for i, j in product(range(1, n + 1), repeat=2) if i != j]
        e = rng.sample(h, rng.randint(0, min(len(h), 3 * n)))
        yield lines((n, len(e)), *e, rng.sample(range(1, n + 1), 2))
    for n in [4, 5, 6, 7]:
        yield lines((n, n - 1), *((i, i + 1) for i in range(1, n)), (1, n))


@record(
    4514,
    "Breadth-first search on directed edges representing exactly three steps. Allow revisiting the target mid-trip.",
    hop_rows(),
)
def triple(x):
    head, *rows, tail = x.splitlines()
    n, m = ints(head)
    s, t = ints(tail)
    if n > 50:
        raise NotImplementedError
    adj = [set() for i in range(n + 1)]
    for r in rows:
        a, b = ints(r)
        adj[a].add(b)
    q = deque([s])
    dist = {s: 0}
    while q:
        u = q.popleft()
        nxt = {u}
        for _ in range(3):
            nxt = {b for i in nxt for b in adj[i]}
        for v in nxt:
            if v not in dist:
                q.append(v)
                dist[v] = dist[u] + 1
    return dist.get(t, -1)
