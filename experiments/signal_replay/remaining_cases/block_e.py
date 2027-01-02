"""Small enumerations and exact arithmetic, part 5."""

from functools import lru_cache
from itertools import permutations, combinations, product
from fractions import Fraction
from . import task, limit, draw, lines, ints, cases


@lru_cache(None)
def count_orientations(n, k):
    v = list(range(n))
    incoming = [set() for _ in v]
    edges = list(combinations(v, 2))

    def rec(i):
        if i == len(edges):
            for group in incoming:
                for a, b, c in combinations(group, 3):
                    if (a in incoming[b]) == (b in incoming[c]) == (c in incoming[a]):
                        return 0
            return 1
        a, b = edges[i]
        answer = 0
        for u, w in ((a, b), (b, a)):
            if len(incoming[w]) < k:
                incoming[w].add(u)
                answer += rec(i + 1)
                incoming[w].remove(u)
        return answer

    return rec(0)


@task(
    1128,
    "Enumerate orientations with bounded indegree, rejecting triangles in any incoming neighborhood.",
    cases(
        *[
            (n, k, p)
            for n in range(4, 7)
            for k in range(n // 2, n)
            for p in (469762049, 998244353)
        ]
    ),
)
def tournament(x):
    n, k, p = ints(x)
    limit(n <= 6 or (n == 7 and k == 3))
    return count_orientations(n, k) % p


def loads():
    r = draw(1134)
    for j in range(14):
        n = 1 + j % 4
        m = 1 + j % 6
        yield lines([n, m], *[r.choices(range(1, 22), k=m) for i in range(n)])


@task(
    1134,
    "Enumerate assignments and minimize load range and worst distance lexicographically.",
    loads(),
)
def assign(x):
    (n, m), *a = map(ints, x.splitlines())
    limit(m <= 8 and n**m < 15000)

    def score(t):
        c = [t.count(i) for i in range(n)]
        return max(c) - min(c), max(a[j][i] for i, j in enumerate(t))

    return min(score(t) for t in product(range(n), repeat=m))


@task(
    1200,
    "Test segment intersection with a filled triangle via exact barycentric coordinates, including boundary points.",
    [
        lines((0, 0, 0), (a, b, z), (0, 0, 3), (3, 0, 3), (0, 3, 3))
        for a, b in [(0, 0), (1, 2), (3, 3), (6, 1), (-1, 1), (6, 0)]
        for z in [2, 3, 6]
    ],
)
def triangle(x):
    p, q, a, b, c = map(ints, x.splitlines())

    def sub(a, b):
        return tuple(i - j for i, j in zip(a, b))

    def det(a, b, c):
        return sum(
            a[j] * (b[(j + 1) % 3] * c[(j + 2) % 3] - b[(j + 2) % 3] * c[(j + 1) % 3])
            for j in range(3)
        )

    u, v, w, k = sub(q, p), sub(a, b), sub(a, c), sub(a, p)
    d = det(u, v, w)
    if d == 0:
        return "HIT"
    t, r, s = (
        Fraction(det(k, v, w), d),
        Fraction(det(u, k, w), d),
        Fraction(det(u, v, k), d),
    )
    return "MISS" if 0 <= t <= 1 and r >= 0 and s >= 0 and r + s <= 1 else "HIT"


@task(
    1242,
    "Keep completing all rectangles with exactly one missing corner.",
    [
        lines(j, *draw(1242 + j).sample(list(product(range(1, 6), range(1, 5))), j))
        for j in range(2, 17)
    ],
)
def rectangles(x):
    h, *v = x.splitlines()
    n = int(h)
    limit(n <= 40)
    s = {tuple(ints(r)) for r in v}
    xx = list(combinations({i for i, j in s}, 2))
    yy = list(combinations({j for i, j in s}, 2))
    while True:
        size = len(s)
        for a, b in product(xx, yy):
            rect = set(product(a, b))
            if len(rect - s) == 1:
                s.update(rect)
        if len(s) == size:
            return len(s) - n


@task(
    1275,
    "Try all permutations and evaluate the small right-associated towers exactly, breaking ties lexicographically.",
    [
        lines(len(a), *a)
        for a in [
            (4,),
            (0, 1),
            (2, 3),
            (2, 4),
            (3, 4),
            (1, 3, 0),
            (0, 0, 2),
            (0, 0, 0),
            (0, 1, 1),
            (2, 2, 2),
            (2, 1, 2),
            (3, 3, 2),
            (1, 4, 3),
            (3, 2, 4),
            (2, 5, 2),
            (1, 9, 2),
        ]
    ],
)
def powers(x):
    n, *a = ints(x)
    limit(n <= 5)

    def value(s):
        u = 1
        for v in reversed(s):
            if v > 1:
                limit(u * v.bit_length() < 10000)
            u = v**u
        return -u, s

    return min(value(s) for s in permutations(a))[1]


def scripts():
    for k in (0, 1, 6, 15):
        for code in [
            ("10 SUB a a 1", "12 IF a 10"),
            ("6 ADD b a a", "4 HALT"),
            ("1 IF a 1",),
            ("10 IF a 110", "11 SET x 1"),
        ]:
            yield lines(len(code) + 1, "5 SET a " + str(k), *code)


@task(
    1287,
    "Interpret each instruction on four-bit values and stop on a repeated full state.",
    scripts(),
)
def tiny(x):
    n, *raw = x.splitlines()
    stmts = [s.split() for s in raw]
    labels = {s[0]: i for i, s in enumerate(stmts)}
    names = sorted({w for s in stmts for w in s if w.islower()})
    vals = dict.fromkeys(names, 0)
    seen = set()
    i = 0

    def get(v):
        return int(v) if v.isdigit() else vals[v]

    while i < len(stmts):
        key = (i, *vals.values())
        if key in seen:
            return "inf"
        limit(len(seen) < 100000)
        seen.add(key)
        line, op, *a = stmts[i]
        i += 1
        if op == "HALT":
            break
        if op == "IF":
            if vals[a[0]]:
                i = labels.get(a[1], len(stmts))
            continue
        v = get(a[1])
        if op != "SET":
            v += (1 if op == "ADD" else -1) * get(a[2])
        if not 0 <= v < 16:
            break
        vals[a[0]] = v
    return [f"{k}={vals[k]}" for k in names]


def dist_trees():
    r = draw(1289)
    for n in range(2, 16):
        vertices = [1] + r.sample(range(2, n + 1), n - 1)
        edges = {
            vertices[j]: (r.choice(vertices[:j]), r.randint(1, 11)) for j in range(1, n)
        }
        yield lines(n, *[edges[i] for i in range(2, n + 1)])


@task(
    1289,
    "Sum shortest-path distances to each prefix of city indices from every possible starting city.",
    dist_trees(),
)
def cities(x):
    (n,), *a = map(ints, x.splitlines())
    limit(n < 100)
    d = [[0 if i == j else 10**12 for i in range(n)] for j in range(n)]
    for i, (p, c) in enumerate(a, 1):
        d[i][p - 1] = d[p - 1][i] = c
    for k, i, j in product(range(n), repeat=3):
        d[i][j] = min(d[i][j], d[i][k] + d[k][j])
    return [min(sum(line[:j]) for line in d) for j in range(1, n + 1)]


@task(
    1304,
    "List all words of positive length up to the bound and take the lower lexicographic median.",
    cases(*product([1, 2, 3, 4], [1, 2, 3, 5])),
)
def words(x):
    k, n = ints(x)
    limit(n <= 20 and k**n < 100000)
    a = sorted(s for i in range(1, n + 1) for s in product(range(1, k + 1), repeat=i))
    return a[(len(a) - 1) // 2]


def lights():
    r = draw(1313)
    for i in range(15):
        n = i + 2
        m = i % 6 + 2
        a = [r.randint(1, m)]
        while len(a) < n:
            a.append(r.choice([j for j in range(1, m + 1) if j != a[-1]]))
        yield lines([n, m], a)


@task(
    1313,
    "Try every favorite setting and compare jumping with advancing for each transition.",
    lights(),
)
def lamp(x):
    n, m, *a = ints(x)
    limit(m * n <= 100000)
    return min(
        sum(min((b - c) % m, 1 + (b - k) % m) for c, b in zip(a, a[1:]))
        for k in range(1, m + 1)
    )
