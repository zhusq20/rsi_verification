"""Legal instances for matches that already have a third public example, set A."""

import random
from functools import lru_cache
from itertools import combinations, product
from math import lcm
from . import lines, ints, record


@record(
    5,
    "Enumerate labels from zero to outdegree, requiring every label below the current label on outgoing neighbors.",
    (
        lines(len(v), v)
        for v in [
            [2, 1],
            [2, 3, 4, 1],
            [2, 3, 4, 5, 1],
            [2, 1, 2],
            [2, 3, 1, 2, 3],
            [2, 1, 2, 3],
            [3, 3, 2, 2],
            [2, 3, 1, 1, 1],
            [2, 3, 1, 3, 4],
            [2, 1, 4, 2, 1, 5],
            [2, 3, 4, 5, 6, 1, 1],
        ]
    ),
)
def grundy_labels(x):
    n, *parents = ints(x)
    if n > 16:
        raise NotImplementedError
    out = [[] for _ in range(n)]
    adjacency = [set() for _ in range(n)]
    for i, p in enumerate(parents):
        assert i != p - 1
        out[p - 1].append(i)
        adjacency[i].add(p - 1)
        adjacency[p - 1].add(i)
    seen = {0}
    for _ in range(n):
        seen = seen.union(*(adjacency[j] for j in seen))
    assert len(seen) == len(parents) == n
    for labels in product(*(range(1 + len(to)) for to in out)):
        for v, to in enumerate(out):
            children = {labels[i] for i in to}
            if labels[v] in children or not set(range(labels[v])) <= children:
                break
        else:
            return "POSSIBLE"
    return "IMPOSSIBLE"


@record(
    84,
    "Try either first cut direction, every position, and both possible second cut directions.",
    (
        lines(v)
        for v in [
            (2, 2),
            (2, 3),
            (2, 5),
            (2, 8),
            (4, 4),
            (7, 11),
            (8, 5),
            (13, 4),
            (3, 12),
            (17, 19),
            (5, 13),
        ]
    ),
)
def chocolate(x):
    h, w = ints(x)
    if max(h, w) > 250:
        raise NotImplementedError
    ans = h * w
    for a, b in [(h, w), (w, h)]:
        for i in range(1, a):
            for c, d in ((a - i, b), (b, a - i)):
                for j in range(1, c):
                    pieces = (i * b, j * d, (c - j) * d)
                    ans = min(ans, max(pieces) - min(pieces))
    return ans


@record(
    143,
    "Explore all adjacent merges, adding the merged weight to the optimal remaining cost.",
    (
        lines(len(v), v)
        for v in [
            [8, 9],
            [42, 1],
            [1, 2, 3],
            [4, 7, 3],
            [7, 1, 1, 7],
            [10, 2, 3, 4, 10],
            [9, 9, 1, 7, 5],
            [5] * 6,
            [10**9, 1, 1, 10**9],
            [7, 4, 13, 9, 2, 11, 1],
        ]
    ),
)
def slimes(x):
    n, *a = ints(x)
    if n > 14:
        raise NotImplementedError

    @lru_cache(None)
    def cost(seq):
        if len(seq) == 1:
            return 0
        return min(
            p + q + cost(seq[:i] + (p + q,) + seq[i + 2 :])
            for i, (p, q) in enumerate(zip(seq, seq[1:]))
        )

    return cost(tuple(a))


@record(
    160,
    "Count paths recursively by their last knight move on the finite target rectangle.",
    (
        lines(v)
        for v in [
            (1, 1),
            (1, 2),
            (2, 1),
            (4, 2),
            (7, 8),
            (7, 5),
            (12, 6),
            (1, 11),
            (13, 20),
            (9, 4),
            (50, 49),
            (11, 16),
        ]
    ),
)
def knight(x):
    u, v = ints(x)
    if max(u, v) > 140:
        raise NotImplementedError

    @lru_cache(None)
    def ways(a, b):
        if a < 0 or b < 0:
            return 0
        if not a and not b:
            return 1
        return ways(a - 1, b - 2) + ways(a - 2, b - 1)

    return ways(u, v) % 1_000_000_007


def transfers():
    rng = random.Random(283)
    for n in range(2, 8):
        for m in (2, n + 3):
            counts = [1] * n
            moves = []
            for _ in range(m):
                a = rng.choice([i for i, c in enumerate(counts) if c > 0])
                b = rng.choice([i for i in range(n) if i != a])
                counts[a] -= 1
                counts[b] += 1
                moves.append((a + 1, b + 1))
            yield lines((n, m), *moves)


@record(
    283,
    "Enumerate possible red positions while tracking the fixed ball counts in every box.",
    transfers(),
)
def ball(x):
    h, *v = x.splitlines()
    n, m = ints(h)
    if n > 1000:
        raise NotImplementedError
    assert len(v) == m
    counts = [0] + [1] * n
    red = {1}
    for r in v:
        a, b = ints(r)
        assert counts[a] > 0 and a != b
        next_red = set()
        for pos in red:
            if pos == a:
                next_red.add(b)
            if counts[a] > (pos == a):
                next_red.add(pos)
        red = next_red
        counts[a] -= 1
        counts[b] += 1
    return len(red)


def bamboo_rows():
    rng = random.Random(289)
    for n in [3, 4, 6, 4, 3, 4, 5, 6, 7, 5, 6]:
        need = sorted(rng.sample(range(10, 85), 3), reverse=True)
        yield lines((n, *need), *(rng.randint(1, 50) for _ in range(n)))


@record(
    289,
    "Assign each bamboo to one of the three targets or discard it, then pay exactly one join per extra stick.",
    bamboo_rows(),
)
def bamboo(x):
    n, a, b, c, *v = ints(x)
    assert n == len(v) and c < b < a
    costs = []
    for assign in product(range(4), repeat=n):
        total = [0] * 4
        for j, u in zip(assign, v):
            total[j] += u
        if min(total[:3]) > 0:
            costs.append(
                sum(abs(t - u) for t, u in zip(total, (a, b, c)))
                + 10 * (n - assign.count(3) - 3)
            )
    return min(costs)


@record(
    321,
    "Sum the least common multiple over unordered pairs of positions.",
    (
        lines(len(v), v)
        for v in [
            [1],
            [4, 7],
            [1, 1, 1],
            [3, 6, 12],
            [13, 17, 1],
            [1, 4, 12, 8],
            [4, 4, 4, 4],
            [7, 15, 9, 5],
            [3, 5, 7, 9, 11, 13],
            [1000000, 999999, 998],
            [7, 7, 15, 24, 4],
        ]
    ),
)
def total_lcm(x):
    n, *v = ints(x)
    if n > 1000:
        raise NotImplementedError
    return sum(lcm(a, b) for a, b in combinations(v, 2)) % 998244353


@record(
    324,
    "Check reachability in both directions in the directed jump graph.",
    (
        lines(len(v), *v)
        for v in [
            [1, 10],
            [10, 10],
            [20, 5, 20],
            [15, 1, 21],
            [10, 10, 19],
            [30, 1, 1, 10],
            [10, 20, 1, 20],
            [21, 2, 22, 1, 25],
            [15] * 5,
            [9, 8, 7, 6],
            [100, 5, 20, 14, 19],
        ]
    ),
)
def trampoline(x):
    n, *v = ints(x)
    if n > 500:
        raise NotImplementedError

    def visit(first):
        seen = {first}
        stack = [first]
        while stack:
            i = stack.pop()
            for j in range(n):
                if j not in seen and v[i] >= 10 * abs(i - j):
                    stack.append(j)
                    seen.add(j)
        return seen

    return "yes" if n - 1 in visit(0) and 0 in visit(n - 1) else "no"


@record(
    360,
    "Check the first odd-round peak and count each subsequent net gain up to the threshold.",
    (
        lines(v)
        for v in [
            (1, 1, 1),
            (5, 10, 10),
            (3, 1, 5),
            (8, 4, 4),
            (5, 3, 1),
            (20, 10, 3),
            (100, 7, 6),
            (24, 6, 3),
            (100, 15, 7),
            (1000, 100, 200),
            (9, 9, 10),
        ]
    ),
)
def threshold(x):
    k, a, b = ints(x)
    if k <= a:
        return 1
    if a <= b:
        return -1
    return 1 + 2 * ((k - a + a - b - 1) // (a - b))


@record(
    421,
    "Enumerate small modulus sets by cost. Each effective remainder strictly decreases the usable modulus.",
    (
        lines(len(a), a, b)
        for a, b in [
            ([0], [1]),
            ([4], [1]),
            ([5], [2]),
            ([9], [4]),
            ([6], [6]),
            ([1, 2], [0, 0]),
            ([7, 4], [3, 1]),
            ([5, 6, 7], [1, 2, 3]),
            ([8, 7, 6], [0, 0, 2]),
            ([3, 7], [2, 2]),
            ([9, 9], [4, 0]),
            ([3, 4], [1, 0]),
        ]
    ),
)
def modulo(x):
    n, a, b = x.splitlines()
    a, b = ints(a), ints(b)
    if a == b:
        return 0
    if not any(b):
        return 2
    if max(a) > 12:
        raise NotImplementedError
    for budget in range(2, 2 ** (max(a) + 1), 2):
        available = [k for k in range(max(a), 0, -1) if budget >> k & 1]
        for start, end in zip(a, b):
            reach = {start}
            for k in available:
                reach.update([z % k for z in reach])
            if end not in reach:
                break
        else:
            return budget
    return -1


@record(
    536,
    "Maximize the signed integer product over subsets before reducing the result.",
    (
        lines((len(a), k), a)
        for k, a in [
            (1, [-3]),
            (2, [-4, -6, -5]),
            (1, [0, -1]),
            (3, [1, -2, -2]),
            (2, [5, -6, 7, -7]),
            (3, [0, 7, -2, -1]),
            (3, [-3, -3, -2, -7, -5]),
            (2, [10**9, 10**9, 1]),
            (2, [1, 2, 3]),
            (4, [1, -2, 0, 3, -4]),
            (3, [7, 9, 0, 1, -12]),
        ]
    ),
)
def products(x):
    from math import prod, comb

    n, k, *a = ints(x)
    if n > 100 or comb(n, k) > 100000:
        raise NotImplementedError
    return max(prod(v) for v in combinations(a, k)) % 1_000_000_007


def fields():
    rng = random.Random(678)
    for w, h, t, p in [
        (1, 1, 1, 0),
        (1, 1, 1, 1),
        (1, 1, 4, 3),
        (2, 3, 1, 6),
        (3, 2, 5, 5),
        (4, 2, 2, 10),
        (2, 3, 2, 0),
        (5, 2, 3, 18),
        (2, 6, 2, 4),
        (3, 3, 1, 9),
        (4, 5, 6, 20),
    ]:
        points = list(product(range(w), range(h), range(t)))
        yield lines(
            (w, h, t),
            p,
            *rng.sample(points, p),
            *[[rng.randint(0, 1) for i in range(w)] for j in range(h)],
        )


@record(
    678,
    "Count one unit of height for each recorded event on an occupied cell.",
    fields(),
)
def fertilize(x):
    size, p, *r = x.splitlines()
    w, h, t = ints(size)
    p = int(p)
    events = list(map(ints, r[:p]))
    cells = list(map(ints, r[p:]))
    assert len(cells) == h and len({tuple(row) for row in events}) == p
    return sum(cells[b][a] for a, b, c in events)


def bombs():
    rng = random.Random(805)
    for h, w, n in [
        (1, 1, 1),
        (1, 3, 3),
        (3, 1, 1),
        (4, 2, 3),
        (4, 4, 8),
        (2, 2, 4),
        (2, 3, 5),
        (3, 5, 6),
        (4, 6, 11),
        (6, 6, 15),
        (5, 4, 8),
    ]:
        positions = list(product(range(1, h + 1), range(1, w + 1)))
        yield lines((h, w, n), *rng.sample(positions, n))


@record(
    805,
    "Enumerate every cell as the chosen row and column intersection, counting each target once.",
    bombs(),
)
def bomber(x):
    head, *r = x.splitlines()
    h, w, n = ints(head)
    if h * w * n > 1_000_000:
        raise NotImplementedError
    targets = list(map(ints, r))
    return max(
        sum(i == a or j == b for a, b in targets)
        for i in range(1, h + 1)
        for j in range(1, w + 1)
    )


@record(
    839,
    "Enumerate products of distinct prime powers for the small inputs, all using primes at most eleven.",
    (lines(n) for n in (2, 3, 4, 6, 8, 9, 10, 12, 16, 24, 30, 36, 48, 72, 81, 90, 100)),
)
def divide(x):
    n = int(x)
    if n > 100:
        raise NotImplementedError
    powers = [2, 3, 4, 5, 7, 8, 9, 11, 16, 25, 27, 32, 49, 64, 81]
    left = n
    for p in (2, 3, 5, 7, 11):
        while left % p == 0:
            left //= p
    if left != 1:
        raise NotImplementedError
    best = 0

    def explore(k, rem, score):
        nonlocal best
        best = max(score, best)
        for i in range(k, len(powers)):
            v = powers[i]
            if rem % v == 0:
                explore(i + 1, rem // v, score + 1)

    explore(0, n, 0)
    return best


def divisions():
    rng = random.Random(850)
    for n in [1, 2, 3, 4, 5, 6, 7, 8, 7, 6, 8]:
        yield lines(
            (n, rng.randint(1, 8), rng.randint(1, 8)), *sorted(rng.sample(range(18), n))
        )


@record(
    850,
    "Count all assignments to two labeled sets that satisfy the pairwise gap restrictions.",
    divisions(),
)
def divisions_count(x):
    n, a, b, *v = ints(x)
    if n > 13:
        raise NotImplementedError
    return (
        sum(
            all(
                p[i] != p[j] or v[j] - v[i] >= (a, b)[p[i]]
                for i, j in combinations(range(n), 2)
            )
            for p in product((0, 1), repeat=n)
        )
        % 1_000_000_007
    )


def food():
    rng = random.Random(1095)
    for n, t in [
        (2, 1),
        (2, 2),
        (3, 2),
        (4, 7),
        (6, 4),
        (5, 8),
        (7, 9),
        (3, 12),
        (7, 20),
        (6, 8),
        (8, 9),
    ]:
        yield lines(
            (n, t), *((rng.randint(1, 8), rng.randint(1, 30)) for i in range(n))
        )


@record(
    1095, "Enumerate a final dish and all subsets eaten before its order time.", food()
)
def dishes(x):
    h, *r = x.splitlines()
    n, t = ints(h)
    if n > 12:
        raise NotImplementedError
    items = list(map(ints, r))
    return max(
        sum(items[i][1] for i in subset) + items[j][1]
        for j in range(n)
        for k in range(n)
        for subset in combinations([i for i in range(n) if i != j], k)
        if sum(items[i][0] for i in subset) < t
    )


def games():
    rng = random.Random(1161)
    for n, k in [
        (2, 1),
        (2, 7),
        (3, 3),
        (3, 15),
        (4, 3),
        (4, 2),
        (5, 8),
        (6, 7),
        (6, 20),
        (7, 3),
        (8, 21),
    ]:
        p = list(range(1, n + 1))
        while any(i == j for i, j in enumerate(p, 1)):
            rng.shuffle(p)
        yield lines((n, k), p, [rng.randint(-20, 16) for i in range(n)])


@record(
    1161,
    "Try each starting square, collecting the landing score for every permitted stopping time.",
    games(),
)
def square_game(x):
    head, perm, score = x.splitlines()
    n, k = ints(head)
    if n * k > 200000:
        raise NotImplementedError
    p, v = ints(perm), ints(score)
    best = -(10**20)
    for i in range(n):
        total = 0
        for t in range(k):
            i = p[i] - 1
            total += v[i]
            best = max(best, total)
    return best


@record(
    1173,
    "Breadth-first search over permutations connected by a single front or back move.",
    (
        lines(len(v), *v)
        for v in [
            [1],
            [2, 1],
            [2, 3, 1],
            [3, 1, 2],
            [3, 2, 1],
            [2, 1, 4, 3],
            [1, 3, 4, 5, 2],
            [4, 3, 2, 5, 1],
            [4, 2, 3, 1, 6, 5],
            [6, 5, 4, 3, 2, 1],
            [2, 5, 4, 6, 1, 3],
        ]
    ),
)
def sort_moves(x):
    from collections import deque

    n, *v = ints(x)
    if n > 7:
        raise NotImplementedError
    goal = tuple(sorted(v))
    seen = {tuple(v)}
    todo = deque([(tuple(v), 0)])
    while todo:
        v, c = todo.popleft()
        if v == goal:
            return c
        for j, a in enumerate(v):
            rest = v[:j] + v[j + 1 :]
            for z in ((a,) + rest, rest + (a,)):
                if z not in seen:
                    seen.add(z)
                    todo.append((z, c + 1))
    raise AssertionError
