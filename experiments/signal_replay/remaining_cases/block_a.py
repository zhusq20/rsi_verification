"""Small training instances with no archived joint pass, part 1."""

from itertools import product
from operator import add, sub, mul
import re
from . import task, limit, lines, ints, draw, arrays, cases


def beauties():
    r = draw(26)
    for i in range(14):
        n = i % 4 + 1
        q = 1 + i % 3
        yield lines(
            [n, q],
            *[[r.randrange(-10, 11) for _ in range(2 * n)] for _ in range(2)],
            *[
                [r.randint(1, 2 * n), r.randint(-18, 18), r.randint(-9, 10)]
                for _ in range(q)
            ],
        )


@task(
    26,
    "Enumerate pairs of balanced walks and recompute the objective after each edit.",
    beauties(),
)
def beauty(x):
    h, a, b, *events = map(ints, x.splitlines())
    n, q = h
    limit(n <= 5)

    def walks(prefix, i, j):
        if i == j == n:
            yield prefix
        if i < n:
            yield from walks(prefix + [1], i + 1, j)
        if j < i:
            yield from walks(prefix + [-1], i, j + 1)

    paths = list(walks([], 0, 0))
    scores = []
    for t, c, d in events:
        a[t - 1], b[t - 1] = c, d
        scores.append(
            max(
                sum(a[i] if p[i] == r[i] else b[i] for i in range(2 * n))
                for p in paths
                for r in paths
            )
        )
    return scores


def grids():
    r = draw(33)
    for n in [1, 2, 2, 3, 3, 3, 4, 4, 4, 5, 5, 6, 7, 8]:
        yield lines(
            n, *["".join(r.choice("124594###") for j in range(n)) for i in range(n)]
        )


@task(
    33,
    "Flood-fill downward and rightward from every non-wall cell, counting distinct destinations.",
    grids(),
)
def cells(x):
    h, *g = x.split()
    n = int(h)
    limit(n <= 25 and len(g) == n and all(len(row) == n for row in g))
    total = 0
    for i, j in product(range(n), repeat=2):
        if g[i][j] == "#":
            continue
        seen = {(i, j)}
        todo = list(seen)
        for a, b in todo:
            for r, c in ((a + 1, b), (a, b + 1)):
                if r < n and c < n and g[r][c] != "#" and (r, c) not in seen:
                    total += int(g[i][j]) * int(g[r][c])
                    seen.add((r, c))
                    todo.append((r, c))
    return total


@task(
    77,
    "Parse with every weak operator order and reduce tied operators from left to right.",
    cases(
        "12",
        "3+4*2",
        "3*4+7",
        "2*(6-9+1)",
        "1-2-3+4",
        "22*2-33+7",
        "(12+4)*(1-9)",
        "1-1*0+3*2",
        "8-1*7-2",
        "3-4*5+6-7*8",
        "0*6+2*5",
        "7-4-3*2-1",
        "((1-7)*2+4)*3",
    ),
)
def priorities(x):
    tokens = re.findall(r"\d+|[()+*\-]", x)
    ops = {"+": add, "-": sub, "*": mul}

    def solve(pref):
        def exp(i, cut):
            v = tokens[i]
            if v == "(":
                a, i = exp(i + 1, 0)
                assert tokens[i] == ")"
                i += 1
            else:
                a = int(v)
                i += 1
            while i < len(tokens) and tokens[i] != ")" and pref[tokens[i]] >= cut:
                op = tokens[i]
                b, i = exp(i + 1, pref[op] + 1)
                a = ops[op](a, b)
            return a, i

        a, i = exp(0, 0)
        assert i == len(tokens)
        return a

    return max(solve(dict(zip(ops, p))) for p in product(range(3), repeat=3))


@task(
    90,
    "Move each larger predecessor to the end of the list, keeping the selected entry fixed.",
    arrays([draw(90 + t).sample(range(1, 100), 1 + t % 10) for t in range(15)]),
)
def move(x):
    n, *a = ints(x)
    limit(n <= 50)
    j = 0
    count = 0
    while j < n:
        while j and a[j - 1] > a[j]:
            j -= 1
            a.append(a.pop(j))
            count += 1
        j += 1
    return count


def trees():
    r = draw(220)
    for n in [2, 3, 4, 5, 5, 6, 6, 7, 8, 8, 9, 10]:
        yield lines(n, *[(r.randrange(1, i), i) for i in range(2, n + 1)])


@task(
    220,
    "Enumerate binary colorings, pruning white leaves until only the connecting subtree remains.",
    trees(),
)
def holes(x):
    h, *edges = x.splitlines()
    n = int(h)
    limit(n <= 12)
    links = [set() for _ in range(n)]
    for row in edges:
        i, j = ints(row)
        links[i - 1].add(j - 1)
        links[j - 1].add(i - 1)
    score = 0
    for b in range(1 << n):
        left = set(range(n))
        while True:
            leaves = {i for i in left if not (b >> i) & 1 and len(links[i] & left) <= 1}
            if not leaves:
                break
            left -= leaves
        score += len(left) - b.bit_count()
    mod = 10**9 + 7
    return score * pow(1 << n, -1, mod) % mod


def edge_coins():
    r = draw(222)
    for i in range(15):
        n = 2 + i % 6
        edges = [(j, j + 1, r.randint(1, 10)) for j in range(1, n)]
        if i % 3:
            edges.extend([(n, 1, r.randint(1, 8))])
        if i % 4 == 2:
            edges.append((1, 1, 8))
        yield lines((n, len(edges), i % 10), *edges)


@task(
    222,
    "Compute maximum net gain along paths and check for a positive cycle on a route to the button.",
    edge_coins(),
)
def coins(x):
    h, *edges = map(ints, x.splitlines())
    n, m, p = h
    limit(n <= 35)
    d = [[float("-inf")] * n for _ in range(n)]
    for j in range(n):
        d[j][j] = 0
    for i, j, w in edges:
        d[i - 1][j - 1] = max(d[i - 1][j - 1], w - p)
    for k, i, j in product(range(n), repeat=3):
        d[i][j] = max(d[i][j], d[i][k] + d[k][j])
    if any(d[i][i] > 0 and d[0][i] + d[i][-1] > float("-inf") for i in range(n)):
        return -1
    return max(0, d[0][-1])


@task(
    229,
    "Try all useful counts of pairs of half-and-half pizzas.",
    cases(
        *[
            (a, b, c, x, y)
            for a, b, c in [(1, 1, 1), (3, 11, 4), (7, 7, 1), (4, 1, 4), (8, 1, 3)]
            for x, y in [(1, 5), (6, 2), (3, 3)]
        ]
    ),
)
def pizza(x):
    a, b, c, i, j = ints(x)
    return min(
        2 * c * k + max(i - k, 0) * a + max(j - k, 0) * b for k in range(max(i, j) + 1)
    )


@task(
    257,
    "Enumerate every ordered pair in the small rectangle and count ordinary Euclidean divisions.",
    [lines(2, (i, i + 1), (1 + i % 4, 2 * i)) for i in range(1, 16)],
)
def counts(x):
    n, *q = x.splitlines()
    answers = []
    for row in q:
        a, b = ints(row)
        limit(a * b <= 10000)
        best = -1
        count = 0
        for i, j in product(range(1, a + 1), range(1, b + 1)):
            v, w = max(i, j), min(i, j)
            steps = 0
            while w:
                v, w = w, v % w
                steps += 1
            if steps > best:
                best = steps
                count = 0
            count += steps == best
        answers.extend([best, count])
    return answers


@task(
    264,
    "Try paying each digit now or passing a carry upwards with complementary change.",
    cases(2, 6, 7, 8, 11, 15, 16, 21, 59, 89, 98, 99, 100, 999, 1102, 45051, 999999),
)
def notes(x):
    cost = [0, 100000000]
    for c in x.strip()[::-1]:
        cost = [
            min(v + abs(int(c) + carry - 10 * j) for carry, v in enumerate(cost))
            for j in range(2)
        ]
    return min(cost[0], cost[1] + 1)


def hear():
    r = draw(291)
    for n in range(2, 17):
        k = r.randint(1, n)
        yield lines((n, k), sorted(r.sample(range(1, n + 1), k)))


@task(291, "Measure each position's distance to the nearest initial source.", hear())
def time(x):
    n, m, *a = ints(x)
    limit(n * m <= 200000)
    return max(min(abs(i - j) for j in a) for i in range(1, n + 1))


def light_cases():
    for power in (0, 7, 21):
        for reach, direction in [(3, 0), (7, 180), (7, 0), (15, 0), (15, 90)]:
            yield lines(
                1, [90, reach, power], [5, 0, 1, 60, 8, direction, 12], [10, 0, 1]
            )


@task(
    314,
    "Find angular intervals covering whole disks and propagate intensity along the acyclic graph.",
    light_cases(),
)
def light(x):
    from math import asin, atan2, degrees, hypot
    from functools import lru_cache

    (n,), origin, *p = map(ints, x.splitlines())
    limit(n <= 10)
    width, length, start = origin

    def interval(a, b):
        dx, dy = b[0] - a[0], b[1] - a[1]
        d = hypot(dx, dy)
        if d + b[2] > a[4] + 1e-6 or d < b[2]:
            return None
        m = a[3] / 2 - degrees(asin(b[2] / d))
        if m < -1e-7:
            return None
        return degrees(atan2(dy, dx)), m

    def covers(ang, z):
        return z is not None and abs((ang - z[0] + 180) % 360 - 180) <= z[1] + 1e-7

    source = [interval([0, 0, 0, width, length], b) for b in p]
    prev = [
        [i for i, a in enumerate(p[:-1]) if i != j and covers(a[5], interval(a, b))]
        for j, b in enumerate(p)
    ]

    def evaluate(angle):
        @lru_cache(None)
        def intensity(j):
            val = start * int(covers(angle, source[j])) + sum(
                intensity(i) for i in prev[j]
            )
            return val if j == n else min(val, p[j][-1])

        return intensity(n)

    return max(
        [0] + [evaluate(z[0] + sign * z[1]) for z in source if z for sign in (1, -1)]
    )


def closures():
    from itertools import combinations

    r = draw(346)
    for i in range(13):
        n = i % 6 + 3
        m = r.randint(1, n)
        yield lines(
            (n, m),
            *[(r.randrange(1, k), k) for k in range(2, n + 1)],
            *r.sample(list(combinations(range(1, n + 1), 2)), m),
        )


@task(
    346,
    "Compute all tree distances and apply every permitted edge addition until stable.",
    closures(),
)
def closure(x):
    from itertools import permutations

    h, *rows = map(ints, x.splitlines())
    n, m = h
    limit(n <= 25)
    d = [[0 if i == j else n for i in range(n + 1)] for j in range(n + 1)]
    for i, j in rows[: n - 1]:
        d[i][j] = d[j][i] = 1
    a = range(1, n + 1)
    for k, i, j in product(a, repeat=3):
        d[i][j] = min(d[i][j], d[i][k] + d[k][j])
    edges = {frozenset(e) for e in rows[n - 1 :]}
    while True:
        was = len(edges)
        for i, j, k in permutations(a, 3):
            if {i, j} in edges and {j, k} in edges:
                v = [d[i][j], d[j][k], d[k][i]]
                if sum(v) == max(v) * 2:
                    edges.add(frozenset((i, k)))
        if was == len(edges):
            return was
