"""Additional small-domain checks for the supplemental questions."""

from itertools import combinations, product
from math import isqrt
from . import supplement, lines, ints, rng, batches, singles


def box_samples():
    r = rng(927)
    for n in range(1, 12):
        a = r.sample(range(1, 25), n)
        queries = [(a[0], a[0]), (1, 25), (30, 50), (8, 17), (1, 7), (17, 17)]
        yield lines(n, a, len(queries), *queries)


@supplement(
    927,
    "Count array entries in each inclusive interval directly. Use distinct labels for new inputs.",
    box_samples(),
)
def ranges(x):
    n, row, q, *queries = x.splitlines()
    a = ints(row)
    return lines(*(sum(lo <= t <= hi for t in a) for lo, hi in map(ints, queries)))


@supplement(
    1024,
    "Try each positive divisor candidate through the smallest of the three integers.",
    batches(
        [
            (1, 1, 1),
            (1, 2, 3),
            (6, 12, 18),
            (60, 30, 90),
            (12, 24, 36),
            (9, 18, 27),
            (100, 75, 25),
            (13, 26, 39),
            (3, 23, 37),
            (84, 84, 84),
            (120, 180, 360),
        ]
    ),
)
def common(x):
    t, *rows = x.splitlines()
    return lines(
        *(
            sum(all(n % i == 0 for n in a) for i in range(1, min(a) + 1))
            for a in map(ints, rows)
        )
    )


def prime(v):
    return v >= 2 and all(v % d for d in range(2, isqrt(v) + 1))


@supplement(
    1167,
    "Trial division through the integer square root, counting each list element separately.",
    [
        lines(len(v), *v)
        for v in [
            (2,),
            (3,),
            (4,),
            (4, 6),
            (2, 2, 2),
            (2, 4, 8, 16),
            (9, 25, 49, 121),
            (23, 29, 31, 33),
            (10, 20, 30, 40),
            (100, 101, 103, 105, 107),
            (999983, 999984),
        ]
    ],
)
def primes(x):
    n, *a = ints(x)
    return sum(map(prime, a))


@supplement(
    1350,
    "Order community sizes numerically. Use distinct values in each generated case.",
    [
        lines(1, len(a), a)
        for a in [
            (1,),
            (2, 1),
            (0, 10),
            (9, 11, 3),
            (11, 1, 8, 4),
            (77, 23, 1),
            (1, 2, 3, 4, 5),
            (5, 4, 3, 2, 1),
            (22, 2, 100),
            (100000000, 0, 7),
        ]
    ],
)
def ordering(x):
    t, *rows = x.splitlines()
    return lines(*(sorted(ints(row)) for row in rows[1::2]))


@supplement(
    1388,
    "Trace both nodes to their common ancestor. Negate each prime. Public answers count 1 positively, new paths avoid 1.",
    batches(
        [
            (2, 2),
            (4, 5),
            (6, 7),
            (8, 9),
            (10, 11),
            (8, 11),
            (12, 15),
            (9, 2),
            (18, 19),
            (9, 17),
            (40, 21),
            (49, 61),
        ]
    ),
)
def path_value(x):
    t, *rows = x.splitlines()
    answer = []
    for a, b in map(ints, rows):
        path = []
        while a != b:
            a, b = max(a, b), min(a, b)
            path.append(a)
            a //= 2
        path.append(a)
        answer.append(sum(-v if prime(v) else v for v in path))
    return lines(*answer)


def omit_words():
    for bad, sentence in [
        (["a"], "a tea and a cup"),
        (["bus"], "bus stop"),
        (["none"], "no one"),
        (["x", "y"], "x z y z"),
        (["a", "the"], "the apple a pear"),
        (["away"], "go away now"),
        (["hi"], "high hill hi there"),
        (["once"], "once upon a time"),
        (["and", "in"], "cats and dogs in town"),
        (["it"], "it is it"),
        (["i", "a"], "i am a writer"),
    ]:
        yield lines(len(bad), *bad, len(sentence.split()), sentence)


@supplement(
    1582,
    "Remove only whole disliked words and join uppercase initials with periods.",
    omit_words(),
)
def acronym(x):
    k, *rows = x.splitlines()
    return ".".join(t[0].upper() for t in rows[-1].split() if t not in rows[: int(k)])


@supplement(
    1674,
    "Count exact integer multiples of K.",
    [
        lines((len(a), k), *a)
        for k, a in [
            (1, [1]),
            (2, [1]),
            (3, [9]),
            (5, [1, 3, 5, 7, 10]),
            (7, [1, 2, 3]),
            (4, [4, 4, 8]),
            (3, [9, 6, 3, 7]),
            (17, [17, 34, 51, 13]),
            (10000000, [1000000000, 9999999]),
            (2, [2, 1, 5, 8]),
        ]
    ],
)
def multiples(x):
    n, k, *a = ints(x)
    return sum(t % k == 0 for t in a)


def word_lists():
    r = rng(1791)
    for i in range(1, 13):
        word = chr(96 + i) + "o" * (1 + i % 4)
        d = [chr(96 + i + v) + "p" * (len(word) - 1) for v in (0, 3, 2, 8, 1)]
        d.append(chr(96 + i + 3) + "q" * (len(word) + 1))
        a = r.sample(d, 1 + i % 5)
        yield lines(word, len(a), *a)


@supplement(
    1791,
    "Restrict to equal word lengths, then compare first letters for equality or an offset of three.",
    word_lists(),
)
def synonyms(x):
    word, n, *a = x.split()
    return [
        sum(len(s) == len(word) and ord(s[0]) - ord(word[0]) == d for s in a)
        for d in [0, 3]
    ]


@supplement(
    1796,
    "Concatenate terms explicitly and reduce each prefix modulo M.",
    singles(
        (1, 1, 1, 3),
        (2, 9, 1, 7),
        (3, 8, 2, 43),
        (4, 99, 3, 73),
        (5, 7, 7, 109),
        (6, 996, 2, 998244353),
        (10, 123, 6, 19),
        (15, 7, 56, 97),
        (17, 4, 1, 2),
        (23, 4999, 900, 1000000000),
        (9, 10**8, 10**8, 999),
    ),
)
def concatenate(x):
    n, a, b, m = ints(x)
    value = 0
    for i in range(n):
        for c in str(a + i * b):
            value = (10 * value + int(c)) % m
    return value


@supplement(
    1856,
    "Subtract the fixed amount until the remaining value is nonpositive.",
    singles(
        (1, 1),
        (1, 2),
        (2, 1),
        (4, 3),
        (4, 2),
        (19, 9),
        (27, 9),
        (10000, 1),
        (10000, 9999),
        (6666, 10000),
        (9999, 3),
    ),
)
def hits(x):
    h, a = ints(x)
    size = 0
    while h > 0:
        h -= a
        size += 1
    return size


def superset_cases():
    r = rng(1904)
    for n in [2, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8]:
        a = sorted(r.sample(range(n), r.randint(1, n)))
        yield lines(n, [len(a), *a])


@supplement(
    1904,
    "Enumerate integer masks and emit exactly those containing every specified bit.",
    superset_cases(),
)
def supersets(x):
    n, m, *a = ints(x)
    out = []
    for mask in range(1 << n):
        if all((mask >> i) & 1 for i in a):
            out.append([str(mask) + ":"] + [i for i in range(n) if (mask >> i) & 1])
    return lines(*out)


def darts_cases():
    r = rng(1923)
    for n in [1, 2, 2, 3, 3, 4, 4, 5, 6, 7, 8, 9]:
        yield lines((n, r.randint(1, 51)), *r.sample(range(1, 21), n), (0, 0))


@supplement(
    1923, "Exhaust four throws including a zero-score skip option.", darts_cases()
)
def darts(x):
    it = iter(ints(x))
    out = []
    while True:
        n, m = next(it), next(it)
        if not n:
            break
        a = [0] + [next(it) for _ in range(n)]
        out.append(max(sum(s) for s in product(a, repeat=4) if sum(s) <= m))
    return lines(*out)


def query_cases():
    r = rng(2087)
    for n in range(2, 13):
        pairs = list(combinations(range(n), 2))
        edges = r.sample(pairs, min(n, len(pairs)))
        queries = [(1, 0, n - 1)]
        for a, b in edges:
            queries.extend([(0, a, b), (1, a, b), (1, 0, n - 1)])
        yield lines((n, len(queries)), *queries)


@supplement(
    2087, "Run a fresh graph traversal for each connectivity query.", query_cases()
)
def query(x):
    h, *rows = x.splitlines()
    n, m = ints(h)
    adj = [set() for _ in range(n)]
    result = []
    for op, a, b in map(ints, rows):
        if op == 0:
            adj[a].add(b)
            adj[b].add(a)
        else:
            seen = {a}
            q = [a]
            while q:
                i = q.pop()
                for j in adj[i] - seen:
                    seen.add(j)
                    q.append(j)
            result.append(int(b in seen))
    return lines(*result)


def tree_cases():
    r = rng(2128)
    for n in range(2, 13):
        yield lines(n, *((r.randrange(i), i, r.randint(1, 10)) for i in range(1, n)))


@supplement(
    2128,
    "Traverse the weighted tree from every possible root and take the maximum distance.",
    tree_cases(),
)
def heights(x):
    n, *rows = x.splitlines()
    adj = [[] for i in range(int(n))]
    for a, b, w in map(ints, rows):
        adj[a].append((b, w))
        adj[b].append((a, w))
    out = []
    for root in range(int(n)):
        seen = {root: 0}
        q = [root]
        while q:
            i = q.pop()
            for j, w in adj[i]:
                if j not in seen:
                    seen[j] = seen[i] + w
                    q.append(j)
        out.append(max(seen.values()))
    return lines(*out)


def pieces():
    r = rng(2212)
    for s in [
        "a",
        "ace",
        "abcd",
        "aaabaa",
        "abcabc",
        "helloworld",
        "letter",
        "xyzxy",
        "aaaaaaa",
        "ababab",
        "testtest",
    ]:
        n = len(s)
        q = [(1, 1, n, n), (1, n, 1, n)]
        for i in range(5):
            a, b = sorted(r.choices(range(1, n + 1), k=2))
            c, d = sorted(r.choices(range(1, n + 1), k=2))
            q.append((a, b, c, d))
        yield lines(s, len(q), *q)


@supplement(
    2212, "Compare the two inclusive one-indexed substrings directly.", pieces()
)
def compare(x):
    s, n, *rows = x.splitlines()
    return lines(
        *(
            "Yes" if s[a - 1 : b] == s[c - 1 : d] else "No"
            for a, b, c, d in map(ints, rows)
        )
    )
