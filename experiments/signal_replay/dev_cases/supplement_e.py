"""Supplemental prompts newly included by a late full-suite pass."""

from itertools import combinations
from math import gcd
from . import supplement, lines, ints, rng, batches


@supplement(
    4,
    "Simulate successively doubled jumps until reaching or passing each target.",
    batches([1, 2, 3, 4, 6, 7, 8, 31, 2**29 - 1, 10**9])
    + batches([14, 15, 16, 30, 32, 63, 126, 127, 128, 1023]),
)
def jumper(x):
    def solve(n):
        pos, step = 0, 1
        while pos < n:
            pos += step
            step *= 2
        return "YES" if pos == n else "NO"

    return lines(*(solve(n) for n in ints(x)[1:]))


def gems_cases():
    r = rng(1272)
    for n in range(1, 12):
        m = r.randint(1, 10)
        k = r.randint(1, n)
        yield lines(
            1,
            (n, m, k),
            r.choices(range(1, 16), k=n),
            r.choices(range(1, 21), k=m),
            r.choices(range(0, 100), k=m),
        )
    yield lines(1, (3, 4, 1), [1, 1, 1], [2, 5, 6, 7], [1, 2, 3, 4])
    yield lines(1, (2, 3, 2), [6, 10], [2, 3, 5], [1, 2, 3])


@supplement(
    1272,
    "Enumerate choices of keys. Add a chest reward once when any chosen key shares a divisor greater than one.",
    gems_cases(),
)
def gems(x):
    n, *rows = x.splitlines()
    it = iter(rows)
    out = []
    for i in range(int(n)):
        size, m, k = ints(next(it))
        keys = ints(next(it))
        chests = ints(next(it))
        scores = ints(next(it))
        out.append(
            max(
                sum(
                    v
                    for c, v in zip(chests, scores)
                    if any(gcd(a, c) > 1 for a in choice)
                )
                for choice in combinations(keys, k)
            )
        )
    return lines(*out)


def ages_cases():
    r = rng(1445)
    for n in range(1, 14):
        names = ["student" + chr(97 + j) for j in range(n)]
        r.shuffle(names)
        ages = r.sample(range(1, 101), n)
        yield lines(1, n, *zip(ages, names), r.randint(1, n))


@supplement(
    1445,
    "Order distinct integer ages from youngest to oldest. Select the one-indexed roll number.",
    ages_cases(),
)
def ages(x):
    it = iter(x.splitlines())
    out = []
    for _ in range(int(next(it))):
        students = []
        for _ in range(int(next(it))):
            a, name = next(it).split()
            students.append((int(a), name))
        out.append(sorted(students)[int(next(it)) - 1][1])
    return lines(*out)


def grid_cases():
    r = rng(2409)
    for i in range(13):
        n, m = i % 4 + 1, i % 5 + 1
        grid = [r.choices(range(-6, 7), k=m) for j in range(n)]
        qs = [(1, 1, 1), (n, m, 2), (1, m, 5), (n, 1, 30)]
        yield lines((n, m, len(qs)), *grid, *qs)


@supplement(
    2409,
    "Start a separate flood fill per query. Compare each neighbor to the current cell. New thresholds are at least one, unlike the public zero-threshold example.",
    grid_cases(),
)
def cells(x):
    header, *rows = x.splitlines()
    n, m, q = ints(header)
    a = list(map(ints, rows[:n]))
    result = []
    for i, j, d in map(ints, rows[n:]):
        seen = {(i - 1, j - 1)}
        stack = list(seen)
        while stack:
            r, c = stack.pop()
            for u, v in ((r, c - 1), (r, c + 1), (r + 1, c), (r - 1, c)):
                if (
                    0 <= u < n
                    and 0 <= v < m
                    and (u, v) not in seen
                    and abs(a[r][c] - a[u][v]) <= d
                ):
                    seen.add((u, v))
                    stack.append((u, v))
        result.append(len(seen))
    return lines(*result)


def fishing_cases():
    r = rng(2545)
    for n in range(1, 12):
        events = [(n, 1), (n, -1), (1, 2), (n, 2)]
        scores = [0] * (n + 1)
        scores[1] += 2
        scores[n] += 2
        for i in range(10):
            j = r.randint(1, n)
            delta = -scores[j] if scores[j] > 0 and i % 2 == 0 else r.randint(1, 10)
            scores[j] += delta
            events.append((j, delta))
        yield lines((n, len(events)), *events)


@supplement(
    2545,
    "After each nonzero event, scan all balances and choose the smallest index attaining the maximum. No balance becomes negative.",
    fishing_cases(),
)
def fishing(x):
    header, *rows = x.splitlines()
    n, q = ints(header)
    scores = [0] * n
    result = []
    for u, v in map(ints, rows):
        scores[u - 1] += v
        best = max(scores)
        result.append((scores.index(best) + 1, best))
    return lines(*result)
