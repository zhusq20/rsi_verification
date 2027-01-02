"""Direct algorithms for small non-archived training problems, part 4."""

from itertools import product, combinations, permutations
from math import factorial
from fractions import Fraction
from . import task, limit, draw, lines, ints, cases, arrays


@task(
    1016,
    "For each vertex, run an unweighted search and count greater-index destinations by distance.",
    cases(*[(i, j, k) for i in range(4, 11) for j, k in [(1, i), (2, i)]]),
)
def paths(x):
    n, u, v = ints(x)
    limit(n < 100)
    out = [0] * n
    for j in range(1, n + 1):
        seen = {j}
        todo = [(j, 0)]
        for a, d in todo:
            if a > j:
                out[d] += 1
            edges = [a - 1, a + 1] + ([v] if a == u else [u] if a == v else [])
            for b in edges:
                if b not in seen and 1 <= b <= n:
                    todo.append((b, d + 1))
                    seen.add(b)
    return out[1:]


def wall_cases():
    r = draw(1041)
    for j in range(12):
        h = 1 + j % 3
        w = 2 + j % 4
        mat = [
            [r.randint(1, 50) if a != b else 0 for a in range(10)] for b in range(10)
        ]
        wall = [r.choices(range(-1, 10), k=w) for i in range(h)]
        wall[0][0] = j % 10
        yield lines([h, w], *mat, *wall)


@task(
    1041,
    "Relax all conversion paths of length up to nine and sum the minimum cost to digit one.",
    wall_cases(),
)
def convert(x):
    h, *rows = map(ints, x.splitlines())
    a = rows[:10]
    d = [v[1] for v in a]
    for _ in range(8):
        d = [min(w + v for w, v in zip(row, d)) for row in a]
    return sum(d[j] for v in rows[10:] for j in v if j >= 0)


@task(
    1062,
    "Apply every order of the distinct remainders.",
    [
        lines([n, 9 + i * 7], draw(1062 + i).sample(range(2, 30), n))
        for i in range(14)
        for n in (1 + i % 7,)
    ],
)
def modulo(x):
    n, v, *a = ints(x)
    limit(n <= 8)
    ans = 0
    for s in permutations(a):
        u = v
        for b in s:
            u %= b
        ans += u
    return ans % 1000000007


@task(
    1090,
    "Use exact rational products for every unordered index pair.",
    [
        lines(
            n,
            *draw(1090 + n).choices(
                [
                    "0.1",
                    "2",
                    "0.5",
                    "0.000000001",
                    "4.25",
                    "4",
                    "16",
                    "1.250",
                    "7.3",
                    "20",
                    "0.0001",
                ],
                k=n,
            ),
        )
        for n in range(2, 17)
    ],
)
def fractions(x):
    n, *a = x.split()
    limit(int(n) < 300)
    return sum((a * b).denominator == 1 for a, b in combinations(map(Fraction, a), 2))


@task(
    1096,
    "Try every batch size before each change in baking rate, stopping as soon as the target is met.",
    cases(*[(n, t) for n in (1, 3, 7, 11, 29, 40) for t in (0, 1, 7)]),
)
def cookies(x):
    from functools import lru_cache

    n, a = ints(x)
    if a >= n:
        return n
    limit(n <= 500)

    @lru_cache(None)
    def time(rate):
        until = (n + rate - 1) // rate
        return min([until] + [k + a + time(rate * k) for k in range(2, until)])

    return time(1)


@task(
    1104,
    "Search every choice of next player and insertion point in the cyclic list.",
    arrays([draw(1104 + i).choices(range(1, 14), k=2 + i % 5) for i in range(15)]),
)
def circle(x):
    from functools import lru_cache

    n, *a = ints(x)
    limit(n <= 7)

    @lru_cache(None)
    def solve(around, remaining):
        if not remaining:
            return 0
        return max(
            (min(around[j - 1], around[j]) if around else 0)
            + solve(around[:j] + (v,) + around[j:], remaining[:i] + remaining[i + 1 :])
            for i, v in enumerate(remaining)
            for j in range(len(around) or 1)
        )

    return solve((), tuple(a))


@task(
    1112,
    "Assign green and blue balls by permutations of the red slots and restore the factor for person identities.",
    [
        lines(n, "".join(draw(i + 1112).sample("RGB" * n, n * 3)))
        for i in range(17)
        for n in [1 + i % 4]
    ],
)
def balls(x):
    n, s = x.split()
    n = int(n)
    limit(n <= 5)
    r, g, b = ([i for i, c in enumerate(s) if c == t] for t in "RGB")
    scores = [
        sum(max(t) - min(t) for t in zip(r, u, v))
        for u in permutations(g)
        for v in permutations(b)
    ]
    return factorial(n) * scores.count(min(scores)) % 998244353


def board():
    r = draw(1124)
    for i in range(14):
        n = 2 + i % 4
        pts = r.sample(list(product(range(5), range(5))), 2 * n)
        yield lines((4, 4, n), *[a + b for a, b in zip(pts[::2], pts[1::2])])
    yield lines((3, 3, 2), (0, 0, 3, 3), (0, 3, 3, 0))
    yield lines((3, 3, 2), (0, 0, 1, 0), (2, 0, 3, 0))


@task(
    1124,
    "Test boundary endpoint alternation for each pair of unavoidable chords.",
    board(),
)
def chords(x):
    (r, c, n), *pairs = map(ints, x.splitlines())
    limit(n < 1000)

    def pos(i, j):
        if j == 0:
            return i
        if i == r:
            return r + j
        if j == c:
            return 2 * r + c - i
        if i == 0:
            return 2 * r + 2 * c - j

    xy = []
    for i, j, u, v in pairs:
        a, b = pos(i, j), pos(u, v)
        if a is not None and b is not None:
            xy.append(sorted([a, b]))
    return (
        "NO"
        if any((a < c < b) != (a < d < b) for (a, b), (c, d) in combinations(xy, 2))
        else "YES"
    )
