"""Direct matrix, pairing, room, and schedule checks."""

from functools import lru_cache
from itertools import permutations, product
from . import task, limit, lines, ints, draw, arrays


def matrices():
    r = draw(4436)
    for j in range(15):
        n = 1 + j // 2
        m = 1 + j
        grid = [r.choices([0, 1], k=n) for _ in range(n)]
        ops = []
        for _ in range(m):
            i, k = r.randint(1, n), r.randint(1, n)
            size = r.randint(1, n - max(i, k) + 1)
            ops.append(
                r.choice(
                    [
                        (0, i, k, size, r.choice(range(0, 361, 90))),
                        (1, i, k, size),
                        (2, i),
                        (3, i),
                        (4, i, k),
                    ]
                )
            )
        yield lines((n, m), *grid, *ops)


@task(
    4436,
    "Apply each matrix operation literally, using connected-component flood fill for the island reversal.",
    matrices(),
)
def matrix(x):
    it = iter(x.splitlines())
    n, m = ints(next(it))
    g = [ints(next(it)) for _ in range(n)]
    for t in it:
        op, i, *q = ints(t)
        i -= 1
        if op in [2, 3]:
            d = 1 if op == 2 else -1
            g[i] = g[i][d:] + g[i][:d]
            continue
        j = q[0] - 1
        if op == 4:
            todo = [(i, j)]
            val = g[i][j]
            while todo:
                u, v = todo.pop()
                if not 0 <= u < n or not 0 <= v < n or g[u][v] != val:
                    continue
                g[u][v] ^= 1
                todo.extend([(u - 1, v), (u + 1, v), (u, v - 1), (u, v + 1)])
            continue
        s = q[1]
        sq = [r[j : j + s] for r in g[i : i + s]]
        if op == 0:
            for _ in range(q[2] // 90):
                sq = [list(t) for t in zip(*sq[::-1])]
        else:
            sq = [[1 - v for v in row] for row in sq]
        for k, row in enumerate(sq):
            g[i + k][j : j + s] = row
    return [z for r in g for z in r]


def pairs():
    r = draw(4441)
    for j in range(16):
        n = 1 + j // 3
        m = [1, 2, 9, 37, 10**9][j % 5]
        yield lines((n, m), r.choices(range(m), k=2 * n))


@task(
    4441,
    "Pair the first remaining value with every possible partner and minimize the worst modular sum.",
    pairs(),
)
def minmax(x):
    n, m, *a = ints(x)
    limit(n <= 7)

    @lru_cache(None)
    def score(s):
        if not s:
            return 0
        return min(
            max((s[0] + s[j]) % m, score(s[1:j] + s[j + 1 :])) for j in range(1, len(s))
        )

    return score(tuple(a))


def apartments():
    r = draw(4455)
    for j in range(16):
        n = j // 2 + 1
        actions = list(product(range(3), range(1, n + 2)))
        actions += [(0, n * (n + 1) // 2), (1, 2000000000)]
        actions = sorted(set(actions))
        m = min(len(actions), j % 7 + 1)
        yield lines((n, m), *r.sample(actions, m))


@task(
    4455,
    "Enumerate every room, adding widths of earlier buildings to the west coordinate. Reject a room if any action targets it.",
    apartments(),
)
def rooms(x):
    n, m, *a = ints(x)
    limit(n < 30)
    actions = set(zip(a[::2], a[1::2]))
    y = 0
    offset = 0
    for i in range(1, n + 1):
        for u, v, w in product(range(1, i + 1), repeat=3):
            if (
                (0, u + offset) not in actions
                and (1, v) not in actions
                and (2, w) not in actions
            ):
                y += 1
        offset += i
    return y


def markets():
    r = draw(4459)
    for j in range(15):
        n = j // 2 + 1
        t = r.randint(2, 20)
        s = r.choice([0, 1, t // 2, t - 1, t])
        a = [(r.randint(0, 12), 1)] + [
            (r.choice([0, 1, 14, 100000]), r.randint(1, 20)) for i in range(n - 1)
        ]
        yield lines((n, t, s), *a)


@task(
    4459,
    "Enumerate the selected shops and the split around the fireworks. Skip the None placeholder. Bounds follow AOJ 0573.",
    markets(),
)
def fireworks(x):
    limit(x.strip() != "None")
    n, t, s, *a = ints(x)
    limit(n <= 12)
    ans = -1
    for mask in range(1, 1 << n):
        items = [i for i in range(n) if mask >> i & 1]
        duration = [a[2 * i + 1] for i in items]
        if any(
            sum(duration[:j]) <= s and sum(duration[j:]) <= t - s
            for j in range(len(items) + 1)
        ):
            ans = max(ans, sum(a[i * 2] for i in items))
    assert ans >= 0
    return ans


def upper_bounds():
    r = draw(4508)
    for n in range(1, 9):
        yield r.choices(range(1, n + 1), k=n)
        yield [r.randint(i, n) for i in r.sample(range(1, n + 1), n)]
        if n <= 6:
            yield [n] * n


@task(
    4508,
    "Enumerate permutations satisfying the pointwise bounds and count inversions from all index pairs.",
    arrays(upper_bounds()),
)
def inversions(x):
    n, *a = ints(x)
    limit(n <= 8)
    return (
        sum(
            sum(p[i] > p[j] for j in range(n) for i in range(j))
            for p in permutations(range(1, n + 1))
            if all(u <= v for u, v in zip(p, a))
        )
        % 1000000007
    )
