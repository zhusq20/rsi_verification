"""Additional enumerated cases for the supplementary set."""

from itertools import combinations, product
from functools import cache
from . import supplement, lines, ints, batches, singles, rng


@supplement(
    3529,
    "Scan admissible departure days backwards and test whether arrival is early enough.",
    batches(
        [
            (1, 1, 1, 1, 1),
            (1, 1, 2, 3, 1),
            (1, 3, 8, 10, 2),
            (1, 3, 8, 10, 7),
            (2, 4, 5, 6, 2),
            (4, 10, 10, 10, 1),
            (10, 14, 18, 23, 22),
            (20, 22, 28, 45, 6),
            (7, 8, 8, 8, 2),
            (500, 700, 1000, 1100, 400),
            (1, 100000, 100000, 100000, 100000),
        ]
    ),
)
def london(x):
    n, *rows = x.splitlines()

    def solve(a, b, c, d, s):
        return next((k for k in range(b, a - 1, -1) if k + s <= c), "STAY IN LONDON")

    return lines(*(solve(*ints(r)) for r in rows))


sign = "CODEFESTIVAL2016"


@supplement(
    3530,
    "Count positions with unequal characters in the intended and actual signs.",
    singles(
        *(sign[:n] + "q" * (16 - n) for n in range(0, 17, 1)), sign.lower(), sign[::-1]
    ),
)
def board(x):
    assert len(x.strip()) == 16
    return sum(a != b for a, b in zip(x.strip(), sign))


@supplement(
    3610,
    "Subtract the study duration from the interval between the two clock times in minutes.",
    singles(
        (0, 0, 0, 1, 1),
        (0, 0, 1, 0, 30),
        (1, 1, 2, 2, 3),
        (4, 50, 5, 10, 12),
        (5, 45, 6, 0, 15),
        (0, 0, 23, 59, 1),
        (6, 42, 11, 3, 58),
        (6, 25, 18, 19, 630),
        (23, 30, 23, 59, 25),
        (10, 11, 12, 13, 14),
        (3, 40, 3, 41, 1),
    ),
)
def study(x):
    h, m, g, r, k = ints(x)
    return 60 * (g - h) + r - m - k


def house_cases():
    r = rng(3651)
    for n in [1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 7, 8]:
        yield lines(1, n, *(r.sample(range(1, 40), 3) for i in range(n)))


@supplement(
    3651,
    "Try every valid coloring of the entire line and compare total costs.",
    house_cases(),
)
def color(x):
    it = iter(ints(x))
    out = []
    for _ in range(next(it)):
        n = next(it)
        if n > 10:
            raise NotImplementedError
        rows = [[next(it) for _ in range(3)] for i in range(n)]
        out.append(
            min(
                sum(row[c] for c, row in zip(seq, rows))
                for seq in product(range(3), repeat=n)
                if all(a != b for a, b in zip(seq, seq[1:]))
            )
        )
    return lines(*out)


def change(count, coins):
    out = [0]
    for n in range(1, count + 1):
        out.append(1 + min(out[n - c] for c in coins if c <= n))
    return out


@supplement(
    3673,
    "Compute the minimum number of coins for every possible amount of change with a shortest-path recurrence.",
    [lines(a, 0) for a in (999, 998, 990, 956, 942, 900, 800, 499, 500, 501, 450, 2)]
    + [lines(1, 21, 701, 811, 999, 0)],
)
def yen(x):
    dp = change(999, [1, 5, 10, 50, 100, 500])
    return lines(*(dp[1000 - v] for v in ints(x)[:-1]))


def subset_cases():
    r = rng(3717)
    for n in range(2, 14):
        yield lines(n, r.randrange(1, n), *r.choices(range(1, 30), k=n))
    yield lines(5, 3, 1, 1, 1, 3, 5)


@supplement(
    3717,
    "Enumerate all subsets of the specified size and compare their ranges.",
    subset_cases(),
)
def width(x):
    n, k, *v = ints(x)
    return min(max(z) - min(z) for z in combinations(v, k))


@supplement(
    3852,
    "Compare complete words to the query after converting to lower case. Stop at the specified sentinel.",
    [
        lines("cat", s, "END_OF_TEXT")
        for s in [
            "cat",
            "cat cat",
            "CAT Cat cat",
            "a cat runs",
            "cats cat CAT",
            "bobcat",
            "a dog",
            "a cat\nCAT\ncaT cat",
            "catalog cat catcat",
            "CaT cat cat cAT Cat cAT",
            "a black cat here\nnow a white cat",
        ]
    ],
)
def words(x):
    w, *v, stop = x.split()
    assert stop == "END_OF_TEXT"
    return sum(t.lower() == w.lower() for t in v)


@supplement(
    3872,
    "A position is winning exactly when it has a legal move to a losing position. Fill all smaller pile sizes first.",
    [
        lines((len(a), k), a)
        for k, a in [
            (1, [1]),
            (2, [1]),
            (3, [1, 2]),
            (4, [1, 2]),
            (5, [2, 3]),
            (6, [3]),
            (7, [1, 3, 4]),
            (10, [2, 5]),
            (12, [1, 2, 3, 4]),
            (19, [4, 5, 7]),
            (30, [3, 7, 15]),
            (42, [42]),
            (100, [2, 4]),
        ]
    ],
)
def stones(x):
    n, k, *a = ints(x)
    win = [False]
    for z in range(1, k + 1):
        win.append(any(not win[z - i] for i in a if i <= z))
    return "First" if win[k] else "Second"


def rotation_cases():
    r = rng(4105)
    for n in range(1, 13):
        a = r.choices(range(5), k=n)
        k = r.randrange(n)
        v = r.randrange(20)
        yield lines(n, a, [z ^ v for z in a[k:] + a[:k]])
    yield lines(4, [1, 2, 1, 2], [1, 2, 1, 2])
    yield lines(3, [1, 1, 1], [7, 7, 7])


@supplement(
    4105,
    "Try every rotation. The first pair fixes x, then test the other pairs directly.",
    rotation_cases(),
)
def rotations(x):
    n, a, b = x.splitlines()
    a, b = ints(a), ints(b)
    out = []
    for k in range(len(a)):
        v = a[k] ^ b[0]
        if all((z ^ v) == y for z, y in zip(a[k:] + a[:k], b)):
            out.append((k, v))
    return lines(*out)


@supplement(
    4122,
    "Enumerate the multiplicity of each available coin, with no dependence on order.",
    [
        lines((n, len(c)), c)
        for n, c in [
            (1, [1]),
            (2, [1, 2]),
            (3, [2]),
            (5, [1, 2, 3]),
            (6, [3, 2, 4]),
            (7, [4, 7, 1]),
            (9, [3, 6]),
            (12, [2, 4, 6, 8]),
            (30, [1, 3, 5, 10, 15]),
            (50, [1, 5, 10]),
            (100, [50, 5, 2]),
            (250, [1, 2, 5, 10, 25]),
        ]
    ],
)
def coins(x):
    n, m, *a = ints(x)

    @cache
    def solve(i, left):
        if i == m:
            return int(left == 0)
        return sum(solve(i + 1, j) for j in range(left, -1, -a[i]))

    return solve(0, n)


@supplement(
    4195,
    "Use the six explicitly enumerated note values. Compute the minimum over every possible last note.",
    batches([1, 2, 3, 5, 7, 9, 10, 12, 15, 17, 50, 100, 101, 152, 500, 1000]),
)
def rupees(x):
    n, *a = ints(x)
    dp = change(max(a), [1, 2, 5, 10, 50, 100])
    return lines(*(dp[i] for i in a))


def treap_cases():
    r = rng(4230)
    for n in range(2, 14):
        keys = r.sample(range(1, 100), n)
        priorities = r.sample(range(1, 100), n)
        rows = [("insert", i, p) for i, p in zip(keys, priorities)]
        root = keys[priorities.index(max(priorities))]
        rows += [
            "print",
            ("find", root),
            ("delete", root),
            ("find", root),
            ("find", 101),
            "print",
        ]
        yield lines(len(rows), *rows)


@supplement(
    4230,
    "Reconstruct each printed treap from the remaining entries by using the maximum priority as each subtree root.",
    treap_cases(),
)
def tree(x):
    n, *rows = x.splitlines()
    d = {}
    out = []

    def preorder(keys):
        if not keys:
            return []
        z = max(keys, key=d.get)
        i = keys.index(z)
        return [z] + preorder(keys[:i]) + preorder(keys[i + 1 :])

    for row in rows:
        op, *a = row.split()
        if op == "insert":
            d.setdefault(int(a[0]), int(a[1]))
        elif op == "delete":
            d.pop(int(a[0]), None)
        elif op == "find":
            out.append("yes" if int(a[0]) in d else "no")
        elif op == "print":
            out.extend([[""] + sorted(d), [""] + preorder(sorted(d))])
    return lines(*out)


def class_cases():
    r = rng(4288)
    for m in range(1, 14):
        n = r.randint(1, min(m, 4))
        teachers = r.sample(["mike", "jim", "ada", "lisa"], n)
        rows = [
            (teachers[j % n], "pupil" + chr(97 + j), age)
            for j, age in enumerate(r.sample(range(8, 26), m))
        ]
        r.shuffle(rows)
        yield lines((n, m), *teachers, *rows)


@supplement(
    4288,
    "Sort teachers by name and students belonging to each teacher by numeric age.",
    class_cases(),
)
def teachers(x):
    header, *rows = x.splitlines()
    n, m = ints(header)
    out = []
    for teacher in sorted(rows[:n]):
        out.append(teacher)
        ages = [(int(v), s) for t, s, v in map(str.split, rows[n:]) if t == teacher]
        out.extend((s, v) for v, s in sorted(ages))
    return lines(*out)


@supplement(
    4310,
    "Scan from left to right, skipping numbers already in the output.",
    [
        lines(len(a), a)
        for a in (
            [0],
            [1, 1],
            [3, 2, 1],
            [1, 2, 1, 2],
            [0, 1, 0, 0, 2],
            [9, 8, 7, 6, 5],
            [3, 3, 1, 4, 1, 5, 9],
            [7] * 7,
            [1, 2, 3, 2, 1],
            [1000000, 0, 1000000],
            [6, 0, 3, 4, 3, 4, 5, 6],
        )
    ],
)
def distinct(x):
    n, *a = ints(x)
    out = []
    for i in a:
        if i not in out:
            out.append(i)
    return out


@supplement(
    4413,
    "Enumerate the inclusive range and check decimal digit symmetry.",
    batches(
        [
            (1, 1),
            (2, 7),
            (8, 11),
            (10, 10),
            (11, 22),
            (12, 21),
            (30, 88),
            (99, 101),
            (100, 200),
            (191, 202),
            (400, 520),
            (999, 1001),
        ]
    ),
)
def palindromes(x):
    n, *rows = x.splitlines()

    def solve(a, b):
        return sum(i for i in range(a, b + 1) if str(i) == str(i)[::-1])

    return lines(*(solve(*ints(r)) for r in rows))


def permutation_cases():
    r = rng(4463)
    for n in range(2, 14):
        a = r.sample(range(1, n + 1), n)
        queries = [(1, n), (1, 1), (n, n)] + [
            sorted(r.choices(range(1, n + 1), k=2)) for _ in range(6)
        ]
        yield lines(n, a, len(queries), *queries)


@supplement(
    4463,
    "Directly test every ordered pair of positions within each specified interval for inversion.",
    permutation_cases(),
)
def inversions(x):
    n, p, q, *rows = x.splitlines()
    a = ints(p)
    return lines(
        *(
            sum(x > y for x, y in combinations(a[lo - 1 : r], 2))
            for lo, r in map(ints, rows)
        )
    )
