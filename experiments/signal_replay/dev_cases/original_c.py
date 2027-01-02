"""Independent calculations for the middle of the original panel."""

from itertools import combinations, product
from . import task, rng, singles, lines, ints


@task(
    108,
    "Increase the socket count by A minus one until the target is reached.",
    singles(
        (2, 1),
        (2, 2),
        (2, 20),
        (3, 2),
        (4, 5),
        (7, 14),
        (7, 13),
        (10, 20),
        (20, 20),
        (20, 1),
        (11, 17),
    ),
)
def sockets(x):
    a, b = ints(x)
    return next(i for i in range(21) if 1 + i * (a - 1) >= b)


def bags():
    r = rng(109)
    for n in [1, 2, 3, 4, 4, 5, 6, 7, 8, 9]:
        yield lines(
            (n, r.randint(4, 19)),
            *([r.randint(1, 6) for _ in range(n)] for k in range(4)),
        )
    yield lines((2, 4), *([[1, 1]] * 4))


@task(
    109,
    "Enumerate the Cartesian product of the four bags by coin, with multiplicity.",
    bags(),
)
def four(x):
    h, *v = x.splitlines()
    n, target = ints(h)
    return sum(sum(t) == target for t in product(*map(ints, v)))


@task(
    110,
    "Iterate the stated second-order recurrence with exact integers.",
    singles(
        (0, 0, 6),
        (3, 5, 1),
        (4, 7, 2),
        (1, 0, 3),
        (1, 1, 4),
        (1, 2, 5),
        (3, 2, 6),
        (0, 1, 8),
        (2, 3, 7),
        (1, 0, 7),
    ),
)
def recurrence(x):
    a, b, n = ints(x)
    for _ in range(n - 1):
        a, b = b, b * b + a
    return a


def addmul():
    r = rng(119)
    for n in range(1, 11):
        a = [r.randint(-10, 10) for i in range(n)]
        q = [
            (r.randint(1, 2), r.randint(0, 6), r.randint(1, 6), r.randint(1, 3))
            for i in range(n)
        ]
        yield lines((n, n, -3, 5), a, *q)
    yield lines((4, 1, -1, 0), [-2, -1, 0, 3], (2, 4, 1, 2))


@task(
    119,
    "Simulate every update. Divide absolute values and restore the sign to round toward zero.",
    addmul(),
)
def update(x):
    h, row, *q = x.splitlines()
    n, m, lo, hi = ints(h)
    a = ints(row)
    for e in q:
        op, z, s, t = ints(e)
        for i, v in enumerate(a):
            if op == 1 and v >= z:
                a[i] = (v + s) * t
            if op == 2 and v <= z:
                a[i] = ((v > s) - (v < s)) * (abs(v - s) // t)
    return sum(lo <= v <= hi for v in a)


@task(
    125,
    "Exhaust disjoint subsets of horizontal and vertical RGW triples.",
    [
        lines((len(b), len(b[0])), *b)
        for b in [
            ("R",),
            ("RGW",),
            ("WGR",),
            ("R", "G", "W"),
            ("RGWRGW",),
            ("RGW", "RGW", "RGW"),
            ("RRR", "GGG", "WWW"),
            ("RRR", "RGW", "WWW"),
            ("RWW", "GGG", "WRR"),
            ("RRRGW", "RGWGW", "WWWRG"),
            ("RG", "GW"),
            ("RGW", "WGR", "RGW"),
        ]
    ],
)
def dumplings(x):
    head, *a = x.splitlines()
    h, w = ints(head)
    valid = []
    for i, j in product(range(h), range(w)):
        for u, v in [(1, 0), (0, 1)]:
            cells = [(i + k * u, j + k * v) for k in range(3)]
            if (
                cells[-1][0] < h
                and cells[-1][1] < w
                and "".join(a[p][q] for p, q in cells) == "RGW"
            ):
                valid.append(set(cells))

    def best(i, used):
        if i == len(valid):
            return 0
        skip = best(i + 1, used)
        return skip if valid[i] & used else max(skip, 1 + best(i + 1, used | valid[i]))

    return best(0, set())


def ancestors():
    r = rng(128)
    for n in range(2, 14):
        parents = [r.randint(1, j - 1) for j in range(2, n + 1)]
        marks = r.sample(range(2, n + 1), min(n - 1, 4))
        queries = [("Q", n)]
        for j in marks:
            queries.extend([("M", j), ("Q", j), ("Q", r.randint(1, n))])
        yield lines((n, len(queries)), *parents, *queries, (0, 0))


@task(
    128,
    "Climb parent pointers until reaching a marked ancestor, including the queried vertex.",
    ancestors(),
)
def nearest(x):
    it = iter(x.split())
    sums = []
    while True:
        n, q = int(next(it)), int(next(it))
        if n == 0:
            break
        p = [0, 0] + [int(next(it)) for i in range(n - 1)]
        marks = {1}
        s = 0
        for i in range(q):
            op, v = next(it), int(next(it))
            if op == "M":
                marks.add(v)
            else:
                while v not in marks:
                    v = p[v]
                s += v
        sums.append(s)
    return lines(*sums)


@task(
    130,
    "Append es after a terminal s and s otherwise.",
    singles(
        "s", "a", "ss", "rose", "miss", "sz", "abc", "xxs", "hello", "buses", "q" * 30
    ),
)
def plural(x):
    s = x.strip()
    return s + ("es" if s.endswith("s") else "s")


def saddle_cases():
    r = rng(132)
    for h, w in [
        (1, 1),
        (1, 4),
        (4, 1),
        (2, 2),
        (2, 3),
        (3, 4),
        (4, 2),
        (5, 3),
        (6, 5),
        (6, 7),
    ]:
        yield lines((h, w), *([r.randint(1, 9) for j in range(w)] for i in range(h)))
    yield lines((2, 2), (1, 2), (2, 1))


@task(
    132,
    "Check all row minima for being column maxima, including tied entries.",
    saddle_cases(),
)
def saddle(x):
    head, *rows = x.splitlines()
    a = list(map(ints, rows))
    h, w = ints(head)
    values = {
        a[i][j]
        for i, j in product(range(h), range(w))
        if a[i][j] == min(a[i]) == max(t[j] for t in a)
    }
    if not values:
        return "GUESS"
    assert len(values) == 1
    return values.pop()


@task(
    137,
    "Take the sorted union of the first and last k integers of a closed interval.",
    singles(
        (1, 1, 1),
        (2, 3, 4),
        (5, 7, 1),
        (1, 10, 2),
        (1, 10, 5),
        (1, 10, 6),
        (5, 30, 9),
        (11, 20, 1),
        (33, 47, 7),
        (999999990, 1000000000, 3),
    ),
)
def ends(x):
    a, b, k = ints(x)
    return lines(
        *sorted(set(range(a, min(a + k, b + 1))) | set(range(max(a, b - k + 1), b + 1)))
    )


@task(
    139,
    "Sum each line until end of input.",
    singles(
        (0, 0), (1, -1), (-7, -9), (1000, 1000), (-1000, -999), (2, 6), (3, 14), (8, 16)
    )
    + [lines((3, -3), (7, 1), (88, 999))],
)
def plus(x):
    return lines(*(sum(ints(t)) for t in x.splitlines()))


def filenames():
    suffixes = ["a", "bin", "js", "log", "xml", "png", "JPG", "rs", "abc", "h3"]
    for ext in suffixes:
        queries = [
            "foo",
            "x." + ext,
            "a.X." + ext,
            "file." + ext.swapcase(),
            "x." + ext + ".gz",
            "a.a",
            "plain.gz",
        ]
        yield lines((2, len(queries)), (ext, "text/test"), ("gz", "app/gzip"), *queries)


@task(
    141,
    "Use a case-sensitive final extension lookup. Names without a period have no extension.",
    filenames(),
)
def mime(x):
    h, *rows = x.splitlines()
    n, q = ints(h)
    types = dict(s.split() for s in rows[:n])
    return lines(
        *(
            types.get(s.rpartition(".")[2] if "." in s else "", "unknown")
            for s in rows[n:]
        )
    )


def paired_arrays():
    yield lines(2, (2, 1), (1, 2))
    yield lines(2, (1, 2), (2, 1))
    r = rng(143)
    for n in [2, 3, 3, 3, 4, 4, 5, 5, 6, 6]:
        a = [r.randint(1, n) for j in range(n)]
        b = r.sample(a, n) if n % 2 else [r.randint(1, n + 1) for j in range(n)]
        yield lines(n, a, b)


@task(
    143,
    "Enumerate permutations reached by up to N minus two swaps. Include a known false pass for two elements.",
    paired_arrays(),
)
def bounded_swap(x):
    head, a, b = x.splitlines()
    n = int(head)
    if n > 7:
        raise NotImplementedError
    a, b = tuple(ints(a)), ints(b)
    states = {a}
    for i in range(n - 1):
        if any(all(x <= y for x, y in zip(t, b)) for t in states):
            return "Yes"
        if i == n - 2:
            break
        new = set()
        for t in states:
            for p, q in combinations(range(n), 2):
                s = list(t)
                s[p], s[q] = s[q], s[p]
                new.add(tuple(s))
        states = new - states
    return "No"


@task(
    144,
    "Partition the polygon into n minus two triangles.",
    singles(4, 5, 6, 7, 8, 10, 11, 12, 24, 44, 59, 98, 99, 100),
)
def polygon(x):
    return (int(x) - 2) * 180


@task(
    145,
    "Apply the strict upper thresholds at 1200 and 2800.",
    singles(0, 1, 88, 1100, 1198, 1199, 1200, 1201, 1337, 2799, 2800, 2801, 4000, 4208),
)
def contest(x):
    r = int(x)
    return "ABC" if r < 1200 else "ARC" if r < 2800 else "AGC"


@task(
    147,
    "Compare the sum of the two masses on each side.",
    singles(
        (1, 1, 1, 1),
        (1, 2, 3, 4),
        (10, 10, 2, 3),
        (1, 2, 2, 1),
        (1, 10, 5, 6),
        (2, 3, 1, 5),
        (7, 3, 4, 2),
        (5, 5, 6, 6),
        (6, 2, 5, 3),
    ),
)
def scale(x):
    a, b, c, d = ints(x)
    return "Balanced" if a + b == c + d else "Left" if a + b > c + d else "Right"
