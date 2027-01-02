"""String, array, and finite grid checks."""

from itertools import product
from math import prod
from . import task, limit, lines, ints, draw, arrays


@task(
    4054,
    "Try all binary replacements. Scan the balance of every interval.",
    [
        lines(z)
        for z in [
            "0",
            "1",
            "?",
            "01",
            "00",
            "11?",
            "???",
            "0?1",
            "0?0",
            "110?1",
            "000111",
            "?0?1?0",
            "00????11",
            "10?1?10",
            "?001?111?",
            "0?000??0011",
        ]
    ],
)
def imbalance(x):
    s = x.strip()
    limit(len(s) <= 20 and s.count("?") <= 12)
    ans = len(s)
    for p in product("01", repeat=s.count("?")):
        it = iter(p)
        b = [1 if (next(it) if t == "?" else t) == "0" else -1 for t in s]
        ans = min(
            ans, max(abs(sum(b[i:j])) for j in range(1, len(b) + 1) for i in range(j))
        )
    return ans


def subwords():
    r = draw(4058)
    for n in range(2, 17):
        s = "".join(r.choices("aabc", k=n))
        left = h = 1
        q = []
        for _ in range(r.randint(3, 27)):
            possible = [
                (t, i, j)
                for t, i, j in [
                    ("L++", left + 1, h),
                    ("L--", left - 1, h),
                    ("R++", left, h + 1),
                    ("R--", left, h - 1),
                ]
                if 1 <= i <= j <= n
            ]
            k, left, h = r.choice(possible)
            q.append(k)
        yield lines((n, len(q)), s, *q)


@task(
    4058,
    "Run the four moves in the spelling used by the examples and insert the observed slices into a set.",
    subwords(),
)
def substrings(x):
    n, m, s, *a = x.split()
    left = 0
    r = 1
    seen = set()
    for cmd in a:
        d = 1 if cmd.endswith("++") else -1
        if cmd[0] == "L":
            left += d
        else:
            r += d
        assert 0 <= left < r <= int(n)
        seen.add(s[left:r])
    return len(seen)


def ranges():
    r = draw(4059)
    for j in range(16):
        n = 2 + j // 3
        data = []
        for i in range(n):
            a = r.choice([1, 2, 3, 8, 10**9 - 4])
            data.append((a, a + r.randrange(4)))
        yield lines(n, *data)


@task(
    4059,
    "Enumerate the Cartesian product of the integer intervals and count distinct doubled medians.",
    ranges(),
)
def median_count(x):
    n, *a = ints(x)
    limit(n <= 12 and prod(j - i + 1 for i, j in zip(a[::2], a[1::2])) < 100000)
    vals = set()
    for v in product(*(range(i, j + 1) for i, j in zip(a[::2], a[1::2]))):
        p = sorted(v)
        vals.add(p[n // 2] + p[(n - 1) // 2])
    return len(vals)


@task(
    4086,
    "Enumerate every coloring of one column at a time and retain the counts consistent with the previous column.",
    arrays(
        [
            [1],
            [5],
            [1, 1],
            [1, 2],
            [3, 2],
            [3, 3],
            [3, 2, 3],
            [2, 1, 2],
            [2, 2, 3],
            [4, 3, 4],
            [1, 1, 1, 1],
            [1, 5, 1, 5],
            [4, 6, 5, 5],
            [4, 4, 4, 4],
            [7, 1, 2, 1, 5],
            [1, 2, 3, 4, 5, 6],
        ]
    ),
)
def grid_colors(x):
    n, *a = ints(x)
    limit(max(a) <= 8 and n <= 20)
    cnt = {(): 1}
    for h in a:
        cnt = {
            b: sum(
                v
                for p, v in cnt.items()
                if all(
                    p[i] + p[i + 1] + b[i] + b[i + 1] == 2
                    for i in range(min(len(p), h) - 1)
                )
            )
            for b in product(range(2), repeat=h)
        }
    return sum(cnt.values()) % 1000000007


def positions():
    r = draw(4203)
    for n in range(2, 10):
        for j in range(2):
            yield lines(n, sorted(r.sample(range(1, 10**9 + 1 if j else 15), n)))


@task(
    4203,
    "Enumerate merge orders with exact branch multiplicities at each state.",
    positions(),
)
def fuse(x):
    from functools import lru_cache

    n, *a = ints(x)
    limit(n <= 13)

    @lru_cache(None)
    def cost(p):
        if len(p) == 1:
            return 1, 0
        ways = total = 0
        for i in range(len(p) - 1):
            w, z = cost(p[:i] + p[i + 1 :])
            ways += w
            total += z + w * (p[i + 1] - p[i])
        return ways, total

    return cost(tuple(a))[1] % 1000000007


@task(
    4219,
    "Perform the prescribed remove-and-insert operations, expanding each newly reached string once.",
    [
        lines((s, k))
        for s, k in [
            ("0", 0),
            ("1", 8),
            ("01", 1),
            ("10", 4),
            ("010", 2),
            ("101", 0),
            ("0011", 1),
            ("0011", 2),
            ("1010", 4),
            ("110010", 1),
            ("000111", 10**9),
            ("111000", 3),
            ("0101010", 1),
            ("0101010", 2),
            ("0101010", 4),
            ("00110101", 5),
        ]
    ],
)
def words(x):
    s, k = x.split()
    limit(len(s) <= 13)
    todo = {s}
    seen = set(todo)
    for _ in range(int(k)):
        todo = {
            v[:i] + "1" + v[i:j] + v[j + 1 :]
            for v in todo
            for j in range(len(v))
            if v[j] == "1"
            for i in range(j)
            if v[i] == "0"
        } - seen
        if not todo:
            break
        seen.update(todo)
    return len(seen) % 998244353


def toys():
    r = draw(4273)
    for d in range(2, 7):
        for n in (2, 3, min(8, d * d)):
            base = r.sample(list(product(range(d), repeat=2)), n)
            yield lines(
                (n, d),
                *[
                    (i + d * r.randint(0, 13), j + d * r.randint(0, 13))
                    for i, j in base
                ],
            )


@task(
    4273,
    "Use distinct residue pairs so each toy can walk independently. Enumerate bounding squares. For the three-toy public check verify a matching bound by explicit rotations.",
    toys(),
)
def rotations(x):
    n, d, *a = ints(x)
    p = set(zip(a[::2], a[1::2]))
    res = {(i % d, j % d) for i, j in p}
    if len(res) != n:
        limit(n <= 3 and d == 1)
        for u, v in p:
            cycle = [(u, v), (u + 1, v), (u + 1, v + 1), (u, v + 1)]
            for t in range(4):
                moved = {
                    cycle[(cycle.index(q) + t) % 4] if q in cycle else q for q in p
                }
                if all(max(z) - min(z) <= 1 for z in zip(*moved)):
                    return 1
        raise NotImplementedError
    for side in range(d):
        for i, j in product(range(d), repeat=2):
            if all((u - i) % d <= side and (v - j) % d <= side for u, v in res):
                return side
    raise AssertionError


def timings():
    r = draw(4286)
    for j in range(15):
        n = 2 + j // 3
        e = [
            (r.randrange(1, v), v, r.randint(1, 8), r.randint(1, 48))
            for v in range(2, n + 1)
        ]
        if j % 4 == 0:
            n += 1
        elif j % 3 == 0:
            e.append((1, n, 1, 100))
        yield lines((n, len(e), 1, n), *e)


@task(
    4286,
    "Enumerate all departure times up to a simple path upper bound. Carry reachable vertices forward to permit waiting.",
    timings(),
)
def travel(x):
    n, m, s, g, *a = ints(x)
    edges = list(zip(a[::4], a[1::4], a[2::4], a[3::4]))
    bound = n * max(a[3::4])
    limit(bound * m <= 100000)
    arrivals = [set() for _ in range(bound + 1)]
    can = {s}
    for t in range(bound + 1):
        can.update(arrivals[t])
        if g in can:
            return t
        for i, j, u, v in edges:
            z = t + (v + t + u - 1) // (t + u)
            if z > bound:
                continue
            if i in can:
                arrivals[z].add(j)
            if j in can:
                arrivals[z].add(i)
    return -1
