"""Legal instances for matches with other public examples, set B."""

from collections import Counter, deque
from fractions import Fraction
from functools import lru_cache
from itertools import combinations, product
from math import gcd
import random
from . import lines, ints, record


@record(
    1181,
    "Make one of each kind and spend the remaining budget on the cheapest.",
    (
        lines((len(a), sum(a) + extra), *a)
        for extra, a in [
            (0, [1, 1]),
            (2, [2, 2]),
            (1, [2, 8]),
            (9, [1, 2, 3]),
            (15, [7, 8, 9]),
            (3, [6, 4, 2]),
            (5, [3, 3, 3, 3]),
            (310, [137, 70, 225]),
            (100, [27, 11, 25, 63]),
            (2001, [1000, 700]),
        ]
    ),
)
def doughnuts(x):
    n, total, *a = ints(x)
    assert n == len(a) and total >= sum(a)
    return n + (total - sum(a)) // min(a)


@record(
    1293,
    "Convert nonrecurring and periodic parts separately to rational numbers and reduce their sum.",
    (
        lines(s)
        for s in (
            "0.5",
            "1.25",
            "3.250",
            "10.0",
            "0.0(3)",
            "2.(09)",
            "0.1(6)",
            "3.(7)",
            "0.(9)",
            "11.01(3)",
            "0.00001",
        )
    ),
)
def repeating(x):
    s = x.strip()
    assert 3 <= len(s) <= 8
    prefix, sep, tail = s.partition("(")
    digits = len(prefix.split(".")[1])
    f = Fraction(prefix)
    if sep:
        block = tail[:-1]
        f += Fraction(int(block), 10**digits * (10 ** len(block) - 1))
    return f"{f.numerator}/{f.denominator}"


@record(
    1395,
    "Search the game tree with only non-losing moves, keeping every remaining length positive.",
    (
        lines((len(a), d), a)
        for d, a in [
            (2, [1]),
            (1, [5]),
            (10, [4]),
            (1, [1, 1]),
            (2, [3, 3]),
            (2, [2, 4]),
            (3, [2, 2, 2]),
            (4, [3, 7, 2]),
            (2, [5, 4, 6]),
            (3, [2, 5, 1, 3]),
            (2, [1, 3, 6, 2]),
        ]
    ),
)
def eat_sticks(x):
    n, d, *a = ints(x)
    if n > 6 or sum(a) > 50:
        raise NotImplementedError

    @lru_cache(None)
    def win(v):
        return any(
            not win(v[:j] + (b - step,) + v[j + 1 :])
            for j, b in enumerate(v)
            for step in range(1, min(d, b - 1) + 1)
        )

    return "First" if win(tuple(a)) else "Second"


def paths():
    for n in range(2, 10):
        edges = [(i, i + 1) for i in range(1, n)]
        yield lines((n, len(edges), 1, n), *edges)
    for pairs in [
        [(1, 2), (2, 3), (3, 4), (4, 5), (5, 6), (1, 3)],
        [(1, 2), (2, 3), (3, 6), (4, 2), (5, 3)],
        [(1, 2), (5, 6), (2, 6), (4, 3), (4, 1)],
        [(1, 6), (2, 5), (5, 6), (1, 4), (3, 2)],
    ]:
        yield lines((6, len(pairs), 1, 6), *pairs)


@record(
    1550,
    "Insert each possible edge and recompute shortest distance. The decrease must equal one per https://judge.u-aizu.ac.jp/onlinejudge/description.jsp?id=2608&lang=ja .",
    paths(),
)
def minus_one(x):
    head, *rows = x.splitlines()
    n, m, s, t = ints(head)
    if n > 40:
        raise NotImplementedError
    edges = [tuple(ints(r)) for r in rows]
    assert m == len(edges)

    def dist(arcs):
        adj = [set() for i in range(n + 1)]
        for a, b in arcs:
            adj[a].add(b)
            adj[b].add(a)
        q = deque([(s, 0)])
        seen = {s}
        while q:
            v, d = q.popleft()
            if v == t:
                return d
            for u in adj[v] - seen:
                seen.add(u)
                q.append((u, d + 1))
        raise ValueError

    old = dist(edges)
    return sum(
        dist(edges + [pair]) == old - 1 for pair in combinations(range(1, n + 1), 2)
    )


@record(
    1658,
    "List substring values as integers, retaining multiplicities and discarding leading zeros.",
    (
        lines((len(s), k), s)
        for k, s in [
            (1, "0"),
            (1, "7"),
            (2, "10"),
            (4, "123"),
            (5, "0000"),
            (8, "0123"),
            (9, "1010"),
            (13, "00888"),
            (16, "123456"),
            (7, "10110"),
            (3, "77"),
        ]
    ),
)
def substring_order(x):
    n, h, s = x.split()
    n = int(n)
    if n > 150:
        raise NotImplementedError
    assert n == len(s)
    return sorted(int(s[i:j]) for i, j in combinations(range(n + 1), 2))[int(h) - 1]


@record(
    1739,
    "Enumerate subsets of distinct labels for each round and recurse on the remaining multiplicities.",
    (
        lines(len(a), a)
        for a in [
            [1],
            [1, 1],
            [1, 2],
            [2, 2, 1],
            [3, 1, 1, 2],
            [1, 1, 1, 1, 2],
            [4, 4, 2, 2, 1, 3],
            [1, 3, 4, 4, 4, 5, 6],
            [1] * 7,
            [3, 3, 2, 2, 1, 1, 4, 4],
            [1, 1, 1, 2, 2, 2, 3, 4, 5],
        ]
    ),
)
def cards(x):
    n, *a = ints(x)
    if n > 12:
        raise NotImplementedError
    assert max(a) <= n

    @lru_cache(None)
    def play(v, k):
        best = 0
        for chosen in combinations([j for j, c in enumerate(v) if c], k):
            b = tuple(c - int(i in chosen) for i, c in enumerate(v))
            best = max(best, 1 + play(b, k))
        return best

    return lines(*(play(tuple(Counter(a).values()), k) for k in range(1, n + 1)))


@record(
    1834,
    "Compare to both possible alternating strings and take the smaller Hamming distance.",
    (
        lines(s)
        for s in (
            "1",
            "00",
            "01",
            "111",
            "101",
            "0101",
            "00111",
            "10001110",
            "11001100",
            "1111111",
            "010101010",
            "00000011",
        )
    ),
)
def alternating(x):
    s = x.strip()
    return min(sum(c != str((j + i) % 2) for j, c in enumerate(s)) for i in (0, 1))


@record(
    1908,
    "Check all unordered pairs first, then test the common divisor of the whole list.",
    (
        lines(len(a), a)
        for a in [
            [1, 1],
            [1, 2, 3],
            [2, 3, 4],
            [4, 6],
            [3, 9, 27],
            [7, 12, 13],
            [11, 11, 1],
            [2, 2, 2, 3, 3, 3],
            [24, 36, 60],
            [15, 25, 35, 7],
            [1, 1, 1, 1],
        ]
    ),
)
def coprime(x):
    n, *a = ints(x)
    if n > 1000:
        raise NotImplementedError
    if all(gcd(i, j) == 1 for i, j in combinations(a, 2)):
        return "pairwise coprime"
    return "setwise coprime" if gcd(*a) == 1 else "not coprime"


def cakes():
    rng = random.Random(1950)
    for a, b, c in [
        (1, 1, 1),
        (2, 1, 1),
        (3, 2, 1),
        (1, 3, 4),
        (2, 2, 2),
        (3, 4, 3),
        (2, 4, 4),
        (2, 1, 5),
        (4, 2, 1),
        (3, 3, 2),
        (3, 2, 3),
    ]:
        yield lines(
            (a, b, c, rng.randint(1, a * b * c)),
            *[[rng.randint(1, 29) for _ in range(n)] for n in (a, b, c)],
        )


@record(
    1950,
    "Enumerate every triple of indices and sort the sums, preserving ties.",
    cakes(),
)
def top_cakes(x):
    head, *a = x.splitlines()
    u, v, w, t = ints(head)
    if u * v * w > 1000000:
        raise NotImplementedError
    return lines(*sorted((sum(y) for y in product(*map(ints, a))), reverse=True)[:t])


def playlists():
    rng = random.Random(1962)
    for n in (1, 2, 3, 4, 5, 6, 7, 8, 10, 13, 15):
        names = list("abcdefghijklmnop"[:n])
        rng.shuffle(names)
        yield lines(n, *[(z, rng.randint(1, 1000)) for z in names], rng.choice(names))


@record(
    1962,
    "Sum the durations after the designated track, excluding that track.",
    playlists(),
)
def songs(x):
    n, *rows, end = x.splitlines()
    parts = [q.split() for q in rows]
    names = [k for k, d in parts]
    assert len(set(names)) == int(n)
    return sum(int(d) for k, d in parts[names.index(end) + 1 :])


def point_sets():
    rng = random.Random(2012)
    for n in (2, 3, 4, 5, 6, 7, 8, 9, 10, 11):
        yield lines(
            (n, rng.randint(2, n)),
            *zip(rng.sample(range(-10, 20), n), rng.sample(range(-5, 20), n)),
        )


@record(
    2012,
    "Bound every size-K subset by its smallest axis-aligned rectangle.",
    point_sets(),
)
def rectangle(x):
    from math import comb

    head, *rows = x.splitlines()
    n, k = ints(head)
    if comb(n, k) > 1_000_000:
        raise NotImplementedError

    def area(g):
        a, b = zip(*g)
        return (max(a) - min(a)) * (max(b) - min(b))

    return min(area(g) for g in combinations(list(map(ints, rows)), k))


@record(
    2175,
    "Enumerate a complete residue cycle of positive multiples.",
    (
        lines(v)
        for v in [
            (1, 1, 0),
            (2, 4, 3),
            (2, 4, 2),
            (3, 4, 0),
            (3, 9, 5),
            (7, 9, 2),
            (9, 3, 2),
            (8, 2, 1),
            (13, 17, 1),
            (99, 100, 99),
            (6, 15, 12),
            (6, 15, 7),
        ]
    ),
)
def choose(x):
    a, b, c = ints(x)
    return "YES" if any(i * a % b == c for i in range(1, b + 1)) else "NO"


@record(
    2283,
    "Enumerate all remaining box counts and test adjacent sums.",
    (
        lines((len(v), k), v)
        for k, v in [
            (1, [1, 1]),
            (0, [0, 1]),
            (3, [5, 0]),
            (1, [3, 4, 2]),
            (4, [4, 4, 4]),
            (0, [1, 0, 4, 0]),
            (5, [2, 4, 5, 1]),
            (3, [0, 3, 2, 1, 3]),
            (20, [4, 3]),
            (2, [3, 2, 2, 1, 3, 1]),
            (2, [3, 0, 0, 3]),
        ]
    ),
)
def candies(x):
    from math import prod

    n, cap, *values = ints(x)
    if n > 16 or prod(v + 1 for v in values) > 1_000_000:
        raise NotImplementedError
    return sum(values) - max(
        sum(a)
        for a in product(*(range(v + 1) for v in values))
        if all(p + q <= cap for p, q in zip(a, a[1:]))
    )


def expressions():
    rng = random.Random(2284)
    for h, w in [
        (1, 1),
        (3, 1),
        (1, 5),
        (2, 2),
        (3, 3),
        (2, 4),
        (4, 4),
        (3, 5),
        (5, 3),
        (5, 5),
        (1, 33),
    ]:
        grid = [
            "".join(rng.choice("+*" if (i + j) % 2 else "123456789") for j in range(w))
            for i in range(h)
        ]
        yield lines((h, w), *grid)
    yield lines((1, 33), "*".join("9" * 17))


@record(
    2284,
    "Enumerate monotone grid paths and sum the products on each path, respecting multiplication precedence.",
    expressions(),
)
def route(x):
    from math import comb, prod

    size, *v = x.splitlines()
    h, w = ints(size)
    if comb(h + w - 2, h - 1) > 200_000:
        raise NotImplementedError
    assert h == len(v) and all(len(s) == w for s in v) and (h + w) % 2 == 0

    def best(i, j, prefix):
        prefix += v[i][j]
        if (i, j) == (h - 1, w - 1):
            return sum(
                prod(int(a) for a in term.split("*")) for term in prefix.split("+")
            )
        return max(
            best(u, t, prefix) for u, t in [(i + 1, j), (i, j + 1)] if u < h and t < w
        )

    result = best(0, 0, "")
    return result if result <= 10**15 else -1


def happiness():
    for j, s in enumerate(
        ["a", "b", "bb", "ab", "aaa", "xyz", "abcc", "bcb", "abcab", "xzy", "k"]
    ):
        n = j + 2
        todo = [
            (2, 1, n),
            (1, 1, n, "z" + s),
            (2, 1, n),
            (1, 1, n - 1, "a"),
            (2, n - 1, n),
            (1, n, n, "a" + s),
            (1, 2, n, s),
            (2, 1, n),
        ]
        yield lines(s, (n, len(todo)), *todo)


@record(
    2378,
    "Append query strings literally, then count matching suffixes among the requested people. The samples allow an exact-length match.",
    happiness(),
)
def happy(x):
    s, size, *queries = x.splitlines()
    n, q = ints(size)
    assert len(queries) == q
    if n * q > 1_000_000:
        raise NotImplementedError
    histories = [""] * (n + 1)
    answers = []
    for r in queries:
        ty, lo, hi, *t = r.split()
        ids = range(int(lo), int(hi) + 1)
        if ty == "1":
            for i in ids:
                histories[i] += t[0]
        else:
            answers.append(sum(histories[i].endswith(s) for i in ids))
    return lines(*answers)


def interval_graphs():
    rng = random.Random(2457)
    for n in [2, 3, 4, 5, 6, 7, 8, 7, 6, 9, 10]:
        m = rng.randint(2, 8)
        yield lines(
            (n, m),
            *[
                (*sorted(rng.sample(range(1, n + 1), 2)), rng.randint(1, 20))
                for i in range(m)
            ],
        )


@record(
    2457,
    "Materialize the interval cliques, then apply repeated edge relaxation.",
    interval_graphs(),
)
def interval_distance(x):
    header, *r = x.splitlines()
    n, m = ints(header)
    if n > 50 or m > 100:
        raise NotImplementedError
    d = [float("inf")] * (n + 1)
    d[1] = 0
    for j in range(n):
        for k in r:
            a, b, w = ints(k)
            for u, v in combinations(range(a, b + 1), 2):
                d[u] = min(d[u], d[v] + w)
                d[v] = min(d[v], d[u] + w)
    return -1 if d[n] == float("inf") else int(d[n])


@record(
    2544,
    "Explore every allowed interval flip up to the limit and take the best consecutive run.",
    (
        lines((len(s), k), s)
        for k, s in [
            (1, "0"),
            (2, "00"),
            (1, "101"),
            (1, "01010"),
            (2, "01010"),
            (2, "0010001"),
            (2, "10100010"),
            (1, "010101"),
            (1, "1000011"),
            (3, "01010101"),
            (2, "1111111"),
            (1, "00000"),
        ]
    ),
)
def hand(x):
    n, k, s = x.split()
    n, k = int(n), int(k)
    if n > 10 or k > 4:
        raise NotImplementedError
    possibilities = {int(s, 2)}
    masks = [((1 << (j - i)) - 1) << i for i, j in combinations(range(n + 1), 2)]
    for _ in range(k):
        possibilities |= {v ^ m for v in possibilities for m in masks}
    return max(len(t) for z in possibilities for t in bin(z)[2:].split("0"))


def partitions():
    rng = random.Random(2629)
    for n in (3, 4, 5, 6, 7, 4, 5, 6, 7, 8, 9, 10):
        edges = [(j, rng.randrange(j)) for j in range(1, n)]
        if n % 2 == 0:
            edges.append((n - 1, 0))
        board = [["0"] * n for _ in range(n)]
        for a, b in edges:
            board[a][b] = board[b][a] = "1"
        yield lines(n, *["".join(v) for v in board])


@record(
    2629,
    "Layer from every root. A same-layer edge prevents bipartition, and the diameter bounds the number of layers.",
    partitions(),
)
def partition_size(x):
    n, *rows = x.split()
    n = int(n)
    width = 0
    for i in range(n):
        seen = {i: 0}
        q = deque([i])
        while q:
            v = q.popleft()
            for j, c in enumerate(rows[v]):
                if c == "0":
                    continue
                if j not in seen:
                    seen[j] = seen[v] + 1
                    q.append(j)
                elif seen[v] == seen[j]:
                    return -1
        assert len(seen) == n
        width = max(width, max(seen.values()) + 1)
    return width
