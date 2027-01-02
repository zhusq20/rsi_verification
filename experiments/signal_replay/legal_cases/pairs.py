"""Checks for the 24 matched tasks with only two public examples."""

from collections import Counter
from decimal import Decimal
from functools import lru_cache
from itertools import combinations, product
from math import gcd
import random

from . import ints, lines, record


def photos():
    for a, b in [
        (["?"], ["?"]),
        (["a", "b"], ["b"]),
        (["?x?"], ["1?"]),
        (["AA", "AB"], ["A"]),
        (["A?", "?B"], ["A?", "?B"]),
        (["B?B", "b0B", "?b?"], ["B?", "?0"]),
        (["0123", "3210"], ["?1"]),
        (["aab", "aba"], ["a?b", "?b?"]),
        (["?0?", "?1?", "?0?"], ["?0", "?1"]),
        (["??", "??"], ["X"]),
        (["AbBaB", "?????"], ["Ba", "a?"]),
    ]:
        yield lines((len(a[0]), len(a), len(b[0]), len(b)), *a, *b)


@record(
    350, "Enumerate translations and compare every pair of non-cloud pixels.", photos()
)
def photo(x):
    head, *rows = x.splitlines()
    w, h, b, a = ints(head)
    grid, pat = rows[:h], rows[h:]
    assert (
        len(pat) == a
        and all(len(z) == w for z in grid)
        and all(len(z) == b for z in pat)
    )
    return sum(
        all(
            pat[r][c] == "?" or grid[i + r][j + c] in ("?", pat[r][c])
            for r in range(a)
            for c in range(b)
        )
        for i in range(h - a + 1)
        for j in range(w - b + 1)
    )


def bags(bounded):
    rng = random.Random(1127)
    for n, w in [
        (1, 1),
        (1, 20),
        (2, 4),
        (3, 10),
        (4, 1),
        (5, 14),
        (6, 7),
        (5, 6),
        (7, 13),
        (4, 33),
        (3, 3),
    ]:
        a = [(rng.randint(1, 12), rng.randint(1, 7)) for _ in range(n)]
        if bounded:
            a = [(v, u, rng.randint(1, 3)) for v, u in a]
        yield lines((n, w), *a)


def bag(x, bounded=False):
    head, *rows = x.splitlines()
    n, cap = ints(head)
    assert n == len(rows)
    goods = [ints(z) + ([] if bounded else [1]) for z in rows]
    choices = [range(min(m, cap // w) + 1) for v, w, m in goods]
    return max(
        sum(k * v for k, (v, w, _) in zip(counts, goods))
        for counts in product(*choices)
        if sum(k * w for k, (v, w, _) in zip(counts, goods)) <= cap
    )


@record(
    (724, 1527), "Enumerate all subsets, using each item at most once.", bags(False)
)
def single_bag(x):
    return bag(x)


@record(4226, "Enumerate all feasible bounded item counts.", bags(True))
def multiple_bag(x):
    return bag(x, True)


@record(
    1150,
    "Exhaust the legal same-value and adjacent-value pairs over counts.",
    (
        lines(len(a), *a)
        for a in [
            (1,),
            (6,),
            (7,),
            (1, 1),
            (1, 0, 1),
            (1, 2, 1),
            (1, 1, 1),
            (2, 3, 2),
            (3, 0, 3, 1, 0),
            (2, 1, 1, 0, 1),
            (0, 0),
            (7, 5, 0, 6, 5),
        ]
    ),
)
def pairs(x):
    n, *a = ints(x)
    assert len(a) == n

    @lru_cache(None)
    def best(counts):
        ans = 0
        for j in range(n):
            for k in range(j, min(n, j + 2)):
                c = list(counts)
                c[j] -= 1
                c[k] -= 1
                if min(c) >= 0:
                    ans = max(ans, 1 + best(tuple(c)))
        return ans

    return best(tuple(a))


@record(
    1156,
    "Score every pair in the tournament, representing grades as decimals.",
    (
        lines(len(v), *(f"{a / 1000:.3f}" for a in v))
        for v in [
            [0, 0],
            [100, 10],
            [4000, 0],
            [500, 500, 500],
            [1234, 1235, 1234],
            [0, 3999, 4000, 3999],
            [1001, 1, 1001, 4000, 1],
            [3, 2, 1, 0, 3, 1],
            [2500, 1000, 1000, 0, 3999, 2000],
            [3999, 0, 1, 2, 3, 3, 4],
        ]
    ),
)
def gpa(x):
    n, *values = x.split()
    a = list(map(Decimal, values))
    assert int(n) == len(a)
    return lines(
        *(
            sum(3 * (v > u) + (v == u) for j, u in enumerate(a) if j != i)
            for i, v in enumerate(a)
        )
    )


@record(
    1243,
    "Minimize over the three choices of unused edge.",
    (
        lines(v)
        for v in [
            (1, 1, 1),
            (100, 100, 100),
            (100, 7, 9),
            (2, 17, 1),
            (21, 4, 12),
            (99, 99, 1),
            (7, 15, 7),
            (1, 100, 1),
            (7, 5, 3),
            (13, 11, 17),
        ]
    ),
)
def airports(x):
    return min(map(sum, combinations(ints(x), 2)))


@record(
    1621,
    "Enumerate all nonempty subsets by position and select the middle sum.",
    (
        lines(len(v), v)
        for v in [
            [1],
            [7],
            [4, 4],
            [1, 2],
            [1, 1, 1, 1],
            [5, 1, 2, 3],
            [1, 1, 1, 10],
            [3, 7, 11],
            [3, 5, 5, 1, 1],
            [9, 2, 3, 4, 17, 1],
            [2, 4, 6, 8, 10],
        ]
    ),
)
def median(x):
    n, *v = ints(x)
    assert len(v) == n and n < 20
    vals = sorted(sum(subset) for k in range(1, n + 1) for subset in combinations(v, k))
    return vals[len(vals) // 2]


@record(
    1799,
    "Enumerate choices of distinct initials for each round, recursively consuming names.",
    (
        lines((len(v), k), *v)
        for k, v in [
            (1, "A"),
            (2, "A"),
            (2, "AB"),
            (3, "AAABBC"),
            (2, "AAAAAB"),
            (3, "ABCCAB"),
            (3, "ABCDABCD"),
            (4, "AABBBCCD"),
            (5, "ABCDEF"),
            (1, ["BOB", "BAT", "BOB"]),
            (2, ["BC", "BD", "CO", "CO", "CC", "DD"]),
        ]
    ),
)
def contests(x):
    n, k, *names = x.split()
    assert len(names) == int(n)

    @lru_cache(None)
    def best(left):
        high = 0
        for ids in combinations([i for i, c in enumerate(left) if c], int(k)):
            v = list(left)
            for i in ids:
                v[i] -= 1
            high = max(high, 1 + best(tuple(v)))
        return high

    return best(tuple(Counter(z[0] for z in names).values()))


def sports():
    rng = random.Random(1876)
    for n, m in [
        (1, 1),
        (2, 1),
        (4, 2),
        (4, 3),
        (3, 4),
        (6, 3),
        (6, 4),
        (7, 6),
        (5, 5),
        (8, 3),
        (8, 5),
        (12, 6),
    ]:
        yield lines((n, m), *(rng.sample(range(1, m + 1), m) for i in range(n)))


@record(
    1876,
    "Enumerate nonempty sports subsets and each participant's first available preference.",
    sports(),
)
def sport(x):
    head, *rows = x.splitlines()
    n, m = ints(head)
    assert n == len(rows) and all(
        sorted(ints(v)) == list(range(1, m + 1)) for v in rows
    )
    return min(
        max(
            Counter(
                next(k for k in ints(r) if mask >> (k - 1) & 1) for r in rows
            ).values()
        )
        for mask in range(1, 2**m)
    )


def mixtures():
    rng = random.Random(2065)
    for n, a, b in [
        (1, 1, 1),
        (2, 3, 4),
        (2, 1, 9),
        (3, 2, 1),
        (4, 1, 1),
        (5, 2, 3),
        (6, 1, 2),
        (7, 1, 1),
        (8, 1, 3),
        (9, 3, 1),
    ]:
        assert gcd(a, b) == 1
        yield lines(
            (n, a, b),
            *(
                (rng.randint(1, 7), rng.randint(1, 7), rng.randint(1, 15))
                for _ in range(n)
            ),
        )
    yield lines((2, 2, 1), (6, 3, 100), (2, 1, 3))
    yield lines((2, 1, 2), (2, 1, 4), (1, 5, 8))


@record(
    2065,
    "Try every nonempty subset and compare the two totals by cross multiplication.",
    mixtures(),
)
def ratios(x):
    h, *rows = x.splitlines()
    n, a, b = ints(h)
    packages = [ints(row) for row in rows]
    feasible = []
    for k in range(1, n + 1):
        for subset in combinations(packages, k):
            u, v, c = map(sum, zip(*subset))
            if u * b == v * a:
                feasible.append(c)
    return min(feasible, default=-1)


@record(
    2119,
    "Remove from the first pile up to exhaustion and spend only the remainder on the second.",
    (
        lines(v)
        for v in [
            (0, 0, 0),
            (1, 0, 3),
            (0, 13, 5),
            (5, 5, 5),
            (9, 11, 22),
            (8, 1, 0),
            (1, 9, 1),
            (7, 5, 9),
            (10**12, 1, 10**12),
            (0, 10**12, 100),
            (11, 3, 2),
        ]
    ),
)
def cookies(x):
    a, b, k = ints(x)
    spent = min(a, k)
    return (a - spent, b - min(b, k - spent))


def trees():
    # A preorder list is cut immediately after each left subtree.
    rng = random.Random(2154)
    for n in [1, 2, 3, 4, 4, 5, 5, 6, 7, 8, 9, 10, 12]:

        def preorder(v):
            if not v:
                return []
            j = rng.randrange(len(v))
            return [v[j]] + preorder(v[:j]) + preorder(v[j + 1 :])

        ids = rng.sample(range(1, n + 1), n)
        yield lines(n, preorder(ids), ids)


@record(
    2154,
    "Split inorder around the next preorder node and emit roots after both children.",
    trees(),
)
def postorder(x):
    n, pre, inside = x.splitlines()
    a = iter(ints(pre))

    def visit(nodes):
        if not nodes:
            return []
        root = next(a)
        j = nodes.index(root)
        return visit(nodes[:j]) + visit(nodes[j + 1 :]) + [root]

    answer = visit(ints(inside))
    assert sorted(answer) == list(range(1, int(n) + 1))
    return answer


@record(
    2189,
    "The geometric sum of unit vectors vanishes at the first whole number of turns.",
    (lines(i) for i in (2, 3, 4, 5, 7, 12, 17, 30, 45, 65, 105, 120, 135, 144, 179)),
)
def angle(x):
    return next(i for i in range(1, 361) if (i * int(x)) % 360 == 0)


@record(
    2221,
    "Explore all triples whose extremes can be removed. Keep the largest reachable distinct multiset.",
    (
        lines(len(a), a)
        for a in [
            [1, 1, 1],
            [4, 5, 6],
            [1, 2, 2],
            [1, 1, 2, 3, 3],
            [2, 2, 2, 4, 5],
            [4, 3, 2, 1, 5],
            [2, 4, 7, 7, 9, 9, 7],
            [7] * 7,
            [1, 3, 2, 4, 2, 2, 6],
            [1, 1, 1, 2, 2, 3, 3, 4, 4],
            [4, 8, 9, 1, 8, 8, 2, 3, 3],
        ]
    ),
)
def eat(x):
    n, *v = ints(x)
    assert n % 2 == 1 and len(v) == n

    @lru_cache(None)
    def best(s):
        if len(set(s)) == len(s):
            return len(s)
        # Sorted positions i,k can both be removed precisely if there is an intervening j.
        return max(
            best(s[:i] + s[i + 1 : k] + s[k + 1 :])
            for i in range(len(s) - 2)
            for k in range(i + 2, len(s))
        )

    return best(tuple(sorted(v)))


@record(
    2484,
    "Compute the mex of legal moves for each area and xor across areas. Move c exchanges one black stone for a white one per https://judge.u-aizu.ac.jp/onlinejudge/description.jsp?id=0401&lang=ja .",
    (
        lines(len(a), *a)
        for a in [
            [(1, 1)],
            [(2, 2)],
            [(1, 1), (1, 1)],
            [(2, 3), (3, 2)],
            [(1, 3), (2, 5), (3, 4)],
            [(4, 2)],
            [(5, 6), (5, 6)],
            [(1, 2), (2, 2), (1, 2)],
            [(3, 5), (3, 4)],
            [(1, 5), (2, 3), (3, 4), (4, 3)],
            [(4, 4), (2, 1)],
        ]
    ),
)
def stones(x):
    @lru_cache(None)
    def grundy(w, b):
        targets = set()
        if w:
            targets.add(grundy(w - 1, b))
        if b:
            targets.add(grundy(w + 1, b - 1))
        for t in range(1, min(w, b) + 1):
            targets.add(grundy(w, b - t))
        return min(set(range(len(targets) + 1)) - targets)

    n, *rows = x.splitlines()
    assert int(n) == len(rows)
    xor = 0
    for s in rows:
        xor ^= grundy(*ints(s))
    return int(xor == 0)


def queries():
    for n, edges in [
        (2, [(1, 2)]),
        (2, [(1, 2), (2, 1)]),
        (3, [(1, 2), (1, 3), (2, 3)]),
        (3, [(1, 2), (1, 3)]),
        (4, [(1, 2), (3, 4)]),
        (4, [(4, 3), (3, 2), (2, 1), (1, 4), (2, 4)]),
        (4, [(3, 1), (1, 2), (2, 3)]),
        (5, [(1, 3), (1, 3), (5, 4), (5, 4)]),
        (6, [(1, 2), (2, 3), (3, 1), (4, 5), (5, 6), (6, 4)]),
        (5, [(1, 5), (5, 4), (4, 3), (3, 2), (2, 1)]),
    ]:
        yield lines((n, len(edges)), *edges)


@record(
    3418,
    "Odd endpoint multiplicity rules out a tree by path parity. All even multiplicities suffice using a star.",
    queries(),
)
def planned(x):
    n, m, *nodes = ints(x)
    assert len(nodes) == 2 * m and max(nodes) <= n
    return "YES" if all(c % 2 == 0 for c in Counter(nodes).values()) else "NO"


@record(
    3478,
    "Enumerate triples of doubling counts within the operation budget.",
    (
        lines(v, k)
        for v, k in [
            ((1, 1, 1), 1),
            ((1, 1, 1), 3),
            ((4, 4, 4), 4),
            ((5, 3, 1), 4),
            ((1, 2, 4), 3),
            ((7, 7, 2), 7),
            ((3, 1, 2), 2),
            ((3, 3, 5), 1),
            ((2, 5, 4), 1),
            ((7, 4, 5), 1),
            ((6, 2, 7), 3),
        ]
    ),
)
def magic(x):
    a, b, c, k = ints(x)
    return (
        "Yes"
        if any(
            a << i < b << j < c << h
            for i, j, h in product(range(k + 1), repeat=3)
            if i + j + h <= k
        )
        else "No"
    )


def graphs():
    rng = random.Random(3958)
    for i in range(11):
        n = 2 + i % 6
        e = [(j, rng.randrange(j)) for j in range(1, n)]
        for a, b in combinations(range(n), 2):
            if (b, a) not in e and rng.random() < 0.3:
                e.append((a, b))
        rng.shuffle(e)
        yield lines((n, len(e)), *e)
    yield lines((3, 3), (0, 2), (2, 1), (1, 0))


@record(
    3958, "Delete each edge and test connectivity with a fresh traversal.", graphs()
)
def bridges(x):
    head, *rows = x.splitlines()
    n, m = ints(head)
    edges = [tuple(sorted(ints(s))) for s in rows]
    assert len(set(edges)) == m
    answer = []
    for cut in edges:
        seen = {0}
        for _ in range(n):
            for p, q in edges:
                if (p, q) != cut and (p in seen or q in seen):
                    seen.update((p, q))
        if len(seen) < n:
            answer.append(cut)
    return lines(*sorted(answer))


@record(
    3989,
    "Try each number of whole-liter bottles and top up in half-liters.",
    (
        lines(v)
        for v in [
            (1, 1, 1),
            (7, 1, 1500),
            (8, 5, 500),
            (7, 4, 501),
            (7, 9, 998),
            (11, 6, 1000),
            (9, 3, 2010),
            (4, 7, 2751),
            (999, 500, 20000),
            (23, 10, 1444),
            (9, 4, 1001),
        ]
    ),
)
def bottles(x):
    a, b, ml = ints(x)
    return min(
        a * i + b * ((max(0, ml - 1000 * i) + 499) // 500)
        for i in range((ml + 999) // 1000 + 1)
    )


@record(
    4003,
    "Every dimension contributes exactly four sticks of one length.",
    (
        lines(a)
        for a in [
            [3] * 12,
            [4] * 8 + [7] * 4,
            [5, 6, 7] * 4,
            [1, 2] * 6,
            [2] * 11 + [3],
            [9] * 3 + [8] * 9,
            list(range(1, 13)),
            [100] * 12,
            [9, 7, 8, 6] * 3,
            [1] * 4 + [8] * 4 + [2] * 3 + [3],
        ]
    ),
)
def box(x):
    a = ints(x)
    assert len(a) == 12
    return "yes" if all(n % 4 == 0 for n in Counter(a).values()) else "no"


def segments():
    rng = random.Random(4007)
    for n, m in [
        (1, 1),
        (1, 2),
        (2, 1),
        (2, 3),
        (3, 4),
        (4, 1),
        (5, 3),
        (2, 6),
        (6, 6),
        (3, 3),
        (5, 4),
    ]:
        a = [rng.randint(1, 5) for _ in range(n)]
        b = [rng.randint(1, 5) for _ in range(m)]
        yield lines((n, m, 5), a, b, 0, 1, 2, 4, 11)


@record(
    4007,
    "Enumerate every pair of nonempty contiguous subarrays and count absolute differences.",
    segments(),
)
def differences(x):
    header, a, b, *qs = x.splitlines()
    n, m, q = ints(header)
    assert len(qs) == q

    def intervals(v):
        return [sum(v[i:j]) for i, j in combinations(range(len(v) + 1), 2)]

    d = Counter(abs(i - j) for i, j in product(intervals(ints(a)), intervals(ints(b))))
    return lines(*(d[int(t)] for t in qs))


@record(
    4330,
    "Reverse the rating reduction for the number of missing contests before ten.",
    (
        lines(v)
        for v in [
            (1, 0),
            (9, 0),
            (10, 0),
            (11, 27),
            (15, 1725),
            (8, 403),
            (1, 4111),
            (4, 12),
            (100, 9),
            (10, 3150),
        ]
    ),
)
def rating(x):
    n, r = ints(x)
    return r + 100 * max(0, 10 - n)


def commands():
    for actions in [
        ["insert 0"],
        ["insert 2", "insert 4"],
        ["insert 3", "insert 3", "delete 3"],
        ["insert 4", "insert 8", "delete 1"],
        ["insert 1", "insert 7", "deleteFirst"],
        ["insert 17", "insert 18", "deleteLast"],
        ["insert 3", "delete 3", "insert 5"],
        ["insert 4", "insert 3", "insert 4", "delete 4"],
        ["insert 5", "insert 6", "insert 7", "deleteLast", "deleteFirst"],
        ["insert 8", "insert 7", "deleteFirst", "deleteLast", "insert 1", "insert 2"],
    ]:
        yield lines(len(actions), *actions)


@record(
    4513,
    "Apply each list operation directly, including first-match deletion.",
    commands(),
)
def linked_list(x):
    n, *ops = x.splitlines()
    assert int(n) == len(ops)
    result = []
    for op in ops:
        command, *args = op.split()
        if command == "insert":
            result.insert(0, args[0])
        else:
            assert result
            if command == "deleteFirst":
                result.pop(0)
            elif command == "deleteLast":
                result.pop()
            elif command == "delete" and args[0] in result:
                result.remove(args[0])
    return result
