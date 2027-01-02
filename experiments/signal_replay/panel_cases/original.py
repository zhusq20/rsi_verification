"""Original development panel. Only the statements and previous test methods guide inputs."""

from . import group, ints, line, lines, serial, task, width


@task(
    2,
    "Take the length of each string. Exercise a full batch and both length limits.",
    serial(
        [
            group("abc"[i % 3] * (i + 1) for i in range(100)),
            group("ab" * 50 for _ in range(100)),
            group(["y" * 99, "t", "x" * 100, "q" * 43]),
            group(["r" * 100]),
        ]
    ),
)
def length(s):
    n, *words = s.split()
    assert len(words) == int(n)
    return lines(map(len, words))


@task(
    5,
    "Check every integer radius in the finite domain using twelve equal central triangles.",
    serial(range(1, 101)),
    exhausted="The domain 1 through 100 is covered.",
)
def polygon(s):
    return 3 * int(s) ** 2


@task(
    7,
    "Prime sieve and interval search for the largest allowable height at each width. Include 2,000 distinct triples near the area cap.",
    serial(
        [
            lines(
                [
                    *(line(99999 - i, 1 + (i * 13) % 1000, 1000) for i in range(2000)),
                    "0 0 0",
                ]
            ),
            lines([*(line(98000 + i, 1, 1000) for i in range(2000)), "0 0 0"]),
            lines(
                [
                    *(
                        line(i, 71, 73)
                        for i in (5, 6, 11, 12, 25, 5182, 5183, 5184, 99999)
                    ),
                    "0 0 0",
                ]
            ),
            lines([*(line(i, 997, 997) for i in range(97520, 99520)), "0 0 0"]),
        ]
    ),
)
def primes(s):
    from bisect import bisect_right
    import math

    possible = bytearray([1]) * 100001
    for p in range(2, 317):
        if possible[p]:
            possible[p * p :: p] = bytes((100000 - p * p) // p + 1)
    primes = [p for p in range(2, 100001) if possible[p]]
    output = []
    for row in s.splitlines():
        m, a, b = ints(row)
        if not m:
            break
        best = 0
        for p in primes:
            if p > math.isqrt(m):
                break
            q = primes[bisect_right(primes, min(m // p, p * b // a)) - 1]
            if p * q > best:
                best = p * q
                pair = line(p, q)
        output.append(pair)
    return lines(output)


@task(
    11,
    "Sum the lengths of valid suffixes. Include long uninterrupted runs and separators.",
    serial(
        [
            group(["a" * 100000, "B" * 99999 + "Z", "y" * 100000]),
            group(["AaBbCcXz" * 12500] * 10),
            group(["BBccAa" * 16666 + "cAbC"] * 10),
            group(["ab" * 24999 + "X" + "BA" * 25000 + "q", "AAZZA", "Zz" * 420]),
        ]
    ),
)
def alphabet(s):
    counts = []
    for word in s.split()[1:]:
        total = suffix = 0
        for c in word:
            suffix = suffix + 1 if c in "abcABC" else 0
            total += suffix
        counts.append(total)
    return lines(counts)


@task(
    14,
    "Check every legal upper bound. The largest power of two is the unique maximizer.",
    serial(range(1, 101)),
    exhausted="The domain 1 through 100 is covered.",
)
def divisible(s):
    return 1 << (int(s).bit_length() - 1)


def pairs_batch():
    return [
        (10**9, [i * 999983 + 1 for i in range(1000)]),
        (1, [10**9] * 1000),
        (999999999, [499999999] * 500 + [500000001] * 500),
        (999999999, [499999999] * 500 + [500000000] * 500),
        (41, [21] * 499 + [19] * 499 + [22]),
        (71, [34, 35, 37, 39] * 250),
    ]


@task(
    21,
    "Search the two nearest complements strictly to the right of each sorted entry. Count repeated positions and tied sums.",
    serial(
        [
            group(line(len(a), k) + "\n" + line(*a) for k, a in pairs_batch()),
            group(
                line(1000, 10**9 - i * 2) + "\n" + line(*[500000000 - i] * 1000)
                for i in range(50)
            ),
            group(
                line(1000, 10**9 - i * 2)
                + "\n"
                + line(*[1 + (j * 4971331) % 10**9 for j in range(1000)])
                for i in range(50)
            ),
            group(line(2, k) + "\n" + line(1, k) for k in (1, 2, 10**9)),
        ]
    ),
)
def unordered(s):
    from bisect import bisect_left, bisect_right

    it = iter(ints(s))
    results = []
    for _ in range(next(it)):
        n, k = next(it), next(it)
        a = sorted(next(it) for _ in range(n))
        best = 10**20
        total = 0
        for i, x in enumerate(a[:-1], 1):
            j = bisect_left(a, k - x, i)
            for y in ([a[j - 1]] if j > i else []) + ([a[j]] if j < n else []):
                value = abs(x + y - k)
                if value < best:
                    best, total = value, 0
                if value == best:
                    total += bisect_right(a, y, i) - bisect_left(a, y, i)
        results.append(line(best, total))
    return lines(results)


@task(
    24,
    "Sweep rows with half-open intervals and a difference array on columns. Include identical seals, one-cell overlaps and edge contacts.",
    serial(
        [
            group(["0 0 1000 1000"] * 100000),
            group(
                line(i % 1000, i // 1000, i % 1000 + 1, i // 1000 + 1)
                for i in range(100000)
            ),
            group(
                line(i % 500, i % 499, 501 + i % 500, 502 + i % 499)
                for i in range(99999)
            ),
            group(
                ["0 0 500 1000"] * 50000
                + ["500 0 1000 1000"] * 49999
                + ["499 999 501 1000"]
            ),
            group(
                [
                    "0 12 1000 709",
                    "999 708 1000 1000",
                    "900 0 999 709",
                    "999 709 1000 995",
                ]
            ),
        ]
    ),
)
def overlap(s):
    from itertools import accumulate

    it = iter(ints(s))
    events = [[] for _ in range(1001)]
    for _ in range(next(it)):
        left, t, r, b = next(it), next(it), next(it), next(it)
        events[t].append((left, r, 1))
        events[b].append((left, r, -1))
    current = [0] * 1001
    result = 0
    for ev in events:
        if ev:
            for left, r, sign in ev:
                current[left] += sign
                current[r] -= sign
            result = max(result, max(accumulate(current)))
    return result


@task(
    30,
    "Count digits equal to two in numbers near both endpoints and with multiple copies.",
    serial([1002, 1022, 1202, 2221, 2229, 2002, 2999, 3204, 6767, 9222, 9992, 9998]),
)
def twos(s):
    return s.strip().count("2")


@task(
    32,
    "Compute extrema and the exact integer sum. Exercise positive and negative totals outside signed 32-bit range.",
    serial(
        width(a)
        for a in [
            [1000000] * 10000,
            [-1000000] * 10000,
            [0] * 4999 + [1000000, -1000000] + [0] * 4999,
            [-1000000 + i * 200 for i in range(10000)],
            [998901] * 9999 + [-998900],
        ]
    ),
)
def statistics(s):
    n, *a = ints(s)
    return line(min(a), max(a), sum(a))


@task(
    42,
    "Keep the most frequent paint. Test ties and heavily skewed rooms.",
    serial(
        [
            group(
                str(len(w)) + "\n" + w
                for w in (
                    "RGB" * 33333 + "R",
                    "BG" * 50000,
                    "R" * 100000,
                    "B" * 99999 + "G",
                )
            ),
            group(
                "100000\n" + "R" * j + "B" * (100000 - 2 * j) + "G" * j
                for j in range(32000, 33000, 100)
            ),
            group(["1\nR", "1\nB", "99999\n" + "GRB" * 33333]),
        ]
    ),
)
def paint(s):
    return lines(len(w) - max(w.count(c) for c in "RGB") for w in s.split()[2::2])


def arrangements():
    from itertools import permutations

    yield from (line(*x) for x in permutations([1, 9, 7, 4]))
    for x in (
        "1111",
        "9740",
        "9999",
        "0001",
        "1971",
        "1477",
        "1774",
        "4979",
        "9704",
        "4980",
        "4444",
        "9178",
    ):
        yield line(*x)


@task(
    49,
    "Compare sorted digits with 1479. Include all positive permutations and near misses.",
    serial(arrangements()),
)
def year_digits(s):
    return "YES" if sorted(ints(s)) == [1, 4, 7, 9] else "NO"


@task(
    55,
    "A rotation must occur in two concatenated copies. Test nearly periodic and repeated strings.",
    serial(
        lines((x, y))
        for x, y in [
            ("a" * 99 + "b", "a" * 40 + "b" + "a" * 59),
            ("ab" * 50, "ba" * 49 + "ab"),
            ("zy" * 50, "yz" * 50),
            ("a" * 99 + "b", "a" * 99 + "c"),
            ("a" * 48 + "xy" * 26, "xy" * 20 + "a" * 48 + "xy" * 6),
            ("tr", "rt"),
            ("qw", "qq"),
        ]
    ),
)
def rotation(s):
    a, b = s.split()
    return "Yes" if len(a) == len(b) and b in a + a else "No"


def rail(m, segments):
    return line(len(segments), m) + "\n" + lines(line(left, r) for left, r in segments)


@task(
    56,
    "Count multiples in each closed range by floor differences. Compress repeated ranges for the large structured batches.",
    serial(
        [
            rail(100000, [(1, 100000)] * 300000),
            rail(
                100000,
                [
                    (100000, 100000),
                    (1, 1),
                    (99991, 99991),
                    (334, 1000),
                    (2, 49999),
                    (50000, 50001),
                ]
                * 50000,
            ),
            rail(1, [(1, 1)] * 299999),
            rail(991, [(j, (j + 991) // 2) for j in range(1, 992)]),
            rail(137, [(j, j + 1) for j in range(1, 137)] + [(136, 136)]),
        ]
    ),
)
def trains(s):
    from collections import Counter

    tokens = iter(ints(s))
    n, m = next(tokens), next(tokens)
    ranges = Counter((next(tokens) - 1, next(tokens)) for _ in range(n))
    return lines(
        sum(c for (left, r), c in ranges.items() if r // d > left // d)
        for d in range(1, m + 1)
    )


@task(
    57,
    "Compare both exact areas. Test near equality and limiting dimensions.",
    serial(
        [
            line(10000, 9999, 9999, 10000),
            line(9999, 9999, 9998, 10000),
            line(1, 9999, 10000, 1),
            line(9998, 10000, 9999, 9999),
            line(10000, 10000, 10000, 9999),
            line(100, 100, 1, 10000),
        ]
    ),
)
def areas(s):
    a, b, c, d = ints(s)
    return max(a * b, c * d)


@task(
    66,
    "The ratio n/phi(n) allows 1 and products of a positive power of two and a nonnegative power of three. Count by binary search.",
    serial(
        [
            group(
                line(left, r)
                for left, r in [
                    (1, 1),
                    (1, 10**18),
                    (2, 10**18),
                    (10**18 - 10000, 10**18),
                    (2**59, 2**59),
                    (3**35, 3**35),
                ]
            ),
            group(line(1 + i, 10**18 - i) for i in range(1000)),
            group(
                line(v - 1, v + 1)
                for v in [
                    2**i * 3**j
                    for i in range(1, 60)
                    for j in range(38)
                    if 2**i * 3**j < 10**18
                ][:1000]
            ),
            group(line(v, v) for v in [3**37, 5**25, 6**22, 2**58, 999999999999999999]),
        ]
    ),
)
def ratio(s):
    from bisect import bisect_left, bisect_right

    valid = [1]
    # For each odd prime factor p the denominator contains p-1. Only
    # one factor two is available in the numerator. If p occurs, p-1
    # divides 2p, forcing p=3 and requiring a factor two in n.
    for i in range(1, 60):
        v = 1 << i
        while v <= 10**18:
            valid.append(v)
            v *= 3
    valid.sort()
    it = iter(ints(s))
    answers = []
    for _ in range(next(it)):
        left, r = next(it), next(it)
        answers.append(bisect_right(valid, r) - bisect_left(valid, left))
    return lines(answers)


@task(
    72,
    "The gap between the two central order statistics counts admissible thresholds.",
    serial(
        width(a)
        for a in [
            [1, 100000] * 50000,
            [50000] * 100000,
            list(range(100000, 0, -1)),
            [1] * 49999 + [2, 99999] + [100000] * 49999,
            [1, 99921],
            [100000] * 50001 + [1] * 49999,
        ]
    ),
)
def problems(s):
    n, *d = ints(s)
    d.sort()
    return d[n // 2] - d[n // 2 - 1]


def orchard(data):
    return width([100000] * 1000) + "\n" + group(data)


@task(
    75,
    "Update each stock until the first overrun or shortfall. Put failures at both ends of long sequences.",
    serial(
        [
            orchard(
                line(1 + (i // 1000) % 2, i % 1000 + 1, 100000) for i in range(100000)
            ),
            orchard(["1 1000 1"] * 99999 + ["1 1000 2"]),
            orchard(
                ["1 987 99999", "2 987 99999"] * 49999 + ["1 987 99999", "2 987 100000"]
            ),
            orchard(["2 911 1"] + ["1 50 1"] * 99999),
            "1\n99998\n4\n1 1 99998\n2 1 99997\n2 1 1\n1 1 99998",
        ]
    ),
)
def apples(s):
    it = iter(ints(s))
    n = next(it)
    cap = [0] + [next(it) for _ in range(n)]
    stock = [0] * (n + 1)
    for _ in range(next(it)):
        t, x, d = next(it), next(it), next(it)
        stock[x] += d if t == 1 else -d
        if not 0 <= stock[x] <= cap[x]:
            return x
    return 0


@task(
    82,
    "Use the proleptic Gregorian calendar. Test centuries, empty windows and the full permitted span.",
    serial(
        [
            "1 2999\n0 0",
            lines([*(line(i, 2999 - i) for i in range(1, 51)), "0 0"]),
            lines([*(line(i - 2, i + 3) for i in range(100, 3000, 100)), "0 0"]),
            "2099 2101\n2400 2400\n2997 2999\n1 3\n4 4\n0 0",
        ]
    ),
)
def leaps(s):
    import calendar

    it = iter(ints(s))
    out = []
    for a, b in zip(it, it):
        if a == b == 0:
            break
        out.append(
            "\n".join(str(y) for y in range(a, b + 1) if calendar.isleap(y)) or "NA"
        )
    return "\n\n".join(out)


@task(
    93,
    "Use inclusion-exclusion on the three upper bounds. Probe both breakpoints and symmetry.",
    serial(
        line(2500, t)
        for t in [
            0,
            1,
            2499,
            2500,
            2501,
            3749,
            3750,
            3751,
            4999,
            5000,
            5001,
            7499,
            7500,
        ]
    ),
)
def triples(s):
    from math import comb

    k, t = ints(s)
    return sum(
        (-1) ** i * comb(3, i) * comb(t - i * (k + 1) + 2, 2)
        for i in range(4)
        if t >= i * (k + 1)
    )


@task(
    95,
    "At most one character may occur an odd number of times in a permuted palindrome.",
    serial(
        [
            group(
                [
                    "abcdefghijklmnopqrstuvwxyz" * 37 + "x" * 38,
                    "ab" * 500,
                    "abcdefg" * 141 + "z" * 13,
                    "zz" * 499 + "xy",
                ]
            ),
            group("z" * i + "w" * (999 - 2 * i) + "f" * i for i in range(100)),
            group(["qwertyuiopasdfghjklzxcvbnm" * 37 + "abcde" * 7 + "pqr"] * 100),
        ]
    ),
)
def palindromes(s):
    from collections import Counter

    return lines(
        max(0, sum(n % 2 for n in Counter(w).values()) - 1) for w in s.split()[1:]
    )


def candy(x, y):
    return lines([len(x), line(*x), line(*y)])


def switch(n):
    return range(1, n + 1), range(n, 0, -1)


@task(
    102,
    "Invert the desired permutation, then count inversions with a binary indexed tree. Include long reversals and interleavings.",
    serial(
        [
            group([candy(*switch(100000))]),
            group(
                [
                    candy(
                        range(1, 100001), [*range(2, 100001, 2), *range(1, 100001, 2)]
                    ),
                    candy(range(100000, 0, -1), range(100000, 0, -1)),
                ]
            ),
            group(candy(*switch(9999 - i)) for i in range(10)),
            group(
                [
                    candy(
                        [*range(4097, 8193), *range(1, 4097)],
                        [*range(8192, 4096, -1), *range(1, 4097)],
                    )
                ]
            ),
        ]
    ),
)
def inversions(s):
    it = iter(ints(s))
    answers = []
    for _ in range(next(it)):
        n = next(it)
        start = [next(it) for _ in range(n)]
        dest = [0] * (n + 1)
        for i in range(1, n + 1):
            dest[next(it)] = i
        swaps = 0
        count = [0] * (n + 1)
        for x in reversed(start):
            j = dest[x] - 1
            while j:
                swaps += count[j]
                j -= j & -j
            j = dest[x]
            while j <= n:
                count[j] += 1
                j += j & -j
        answers.append(swaps)
    return lines(answers)


@task(
    103,
    "Append one more 3 per century. Try every allowed century.",
    serial(range(0, 10001, 100)),
    exhausted="All 101 centuries are covered.",
)
def identifier(s):
    return "ai1" + "3" * (3 + int(s) // 100)


@task(
    108,
    "Divide the extra sockets by each strip's net gain, rounding up. Cover the finite grid.",
    serial(line(a, b) for a in range(2, 21) for b in range(1, 21)),
    exhausted="All 380 pairs of legal arguments are covered.",
)
def sockets(s):
    a, b = ints(s)
    return (b + a - 3) // (a - 1)


def coin_bags(t, a, b, c, d):
    assert len(a) == len(b) == len(c) == len(d) <= 1000
    assert 1 <= t <= 1016 and all(1 <= x <= 1016 for z in (a, b, c, d) for x in z)
    return lines([line(len(a), t), *(line(*z) for z in (a, b, c, d))])


@task(
    109,
    "Multiply the frequencies of complementary pair sums. Use the stated N limit and amounts at most 1016 under either reading of the bound.",
    serial(
        [
            coin_bags(4, *([[1] * 1000] * 4)),
            coin_bags(1016, *([range(1, 1001)] * 4)),
            coin_bags(
                1015,
                [1, 2] * 500,
                [5] * 1000,
                [2, 4, 9, 1004] * 250,
                [1003, 1007, 1001, 4] * 250,
            ),
            coin_bags(3, *([[1] * 1000] * 4)),
            coin_bags(
                1016, [1] * 999 + [1000], [3] * 1000, [5] * 999 + [12], [8] * 999 + [1]
            ),
        ]
    ),
)
def coins(s):
    from collections import Counter

    n, t, *z = ints(s)
    a, b, c, d = [Counter(z[i : i + n]) for i in range(0, 4 * n, n)]

    def pairs(u, v):
        m = Counter()
        for x, k in u.items():
            for y, weight in v.items():
                m[x + y] += k * weight
        return m

    p, q = pairs(a, b), pairs(c, d)
    return sum(k * q[t - v] for v, k in p.items())


def ancestor_run(p, operations):
    return lines([line(len(p) + 1, len(operations)), *p, *operations, "0 0"])


@task(
    128,
    "Work backwards, removing marks and compressing paths only towards still marked ancestors. Stress a deep chain, a star and marks at self.",
    serial(
        [
            ancestor_run(range(1, 100000), ["Q 100000"] * 100000),
            ancestor_run(
                range(1, 100000),
                [v for j in range(50000) for v in (f"M {2 + j}", "Q 100000")],
            ),
            ancestor_run(
                [1] * 99999,
                [
                    v
                    for j in range(50000)
                    for v in (f"M {100000 - j}", f"Q {100000 - j}")
                ],
            ),
            "1 3\nQ 1\nQ 1\nQ 1\n5 5\n4\n5\n1\n4\nQ 3\nM 4\nQ 3\nM 5\nQ 3\n0 0",
        ]
    ),
)
def ancestors(s):
    it = iter(s.split())
    sums = []
    while True:
        n, q = int(next(it)), int(next(it))
        if n == 0:
            break
        tree = [0, 1] + [int(next(it)) for _ in range(n - 1)]
        ops = [(next(it), int(next(it))) for _ in range(q)]
        marked = [0] * (n + 1)
        marked[1] = 1
        for t, v in ops:
            if t == "M":
                marked[v] += 1
        up = [i if marked[i] else tree[i] for i in range(n + 1)]
        result = 0
        for t, v in reversed(ops):
            if t == "Q":
                while up[v] != v:
                    up[v] = up[up[v]]
                    v = up[v]
                result += v
            else:
                marked[v] -= 1
                if not marked[v]:
                    up[v] = tree[v]
        sums.append(result)
    return lines(sums)


@task(
    130,
    "Append es only to nouns ending in s. Probe long nouns and adjacent suffixes.",
    serial(
        [
            "s" * 1000,
            "s" * 999 + "q",
            "q" * 999 + "s",
            "ab" * 500,
            "sssssas",
            "sis",
            "xssx",
            "ssxss",
        ]
    ),
)
def nouns(s):
    word = s.strip()
    return word + ("es" if word.endswith("s") else "s")


@task(
    137,
    "Enumerate each requested fringe without iterating over the interior. Test a large range and the overlap threshold.",
    serial(
        [line(1, 10**9, k) for k in (1, 2, 100)]
        + [
            line(10**9 - i, 10**9, 100)
            for i in (0, 1, 98, 99, 100, 197, 198, 199, 200, 201)
        ]
    ),
)
def fringes(s):
    a, b, k = ints(s)
    return lines([*range(a, min(b + 1, a + k)), *range(max(a + k, b + 1 - k), b + 1)])


@task(
    139,
    "Read pairs until end of file. The statement does not bound the number of rows.",
    serial(
        [
            lines(line(i, -i) for i in range(-1000, 1001)),
            lines(line(i, i) for i in range(1000, -1001, -1)),
            lines(line(i % 2001 - 1000, (737 * i) % 2001 - 1000) for i in range(20000)),
            "0 0\n-918 -2\n1000 1000\n-1 -2\n6 1",
        ]
    ),
)
def addition(s):
    return lines(sum(ints(x)) for x in s.splitlines() if x.strip())


@task(
    141,
    "Look up the last case-sensitive suffix. Include repeated periods and maximum lengths.",
    serial(
        [
            lines(
                [
                    "100 100",
                    *(f"e{i:09} text/{i:045}" for i in range(100)),
                    *("z" * 39 + f".e{i:09}" for i in range(99, -1, -1)),
                ]
            ),
            lines(
                [
                    "3 10",
                    "tt text/plain",
                    "TT image/png",
                    "7 x/y",
                    "tt",
                    "a.b.7",
                    ".tt",
                    "..TT",
                    "z.tT",
                    "x.tt.",
                    "TT.7.tt",
                    ".",
                    "x.TT.7",
                    "a.7.TT",
                ]
            ),
            lines(["1 100", "y a/b", *("x." * 24 + "xy" for _ in range(100))]),
        ]
    ),
)
def extensions(s):
    it = iter(s.split())
    n, q = int(next(it)), int(next(it))
    mapping = dict((next(it), next(it)) for _ in range(n))
    out = []
    for _ in range(q):
        name = next(it)
        out.append(
            mapping.get(name.rsplit(".", 1)[1], "unknown") if "." in name else "unknown"
        )
    return lines(out)


@task(
    144,
    "Sum the angles of the n minus two triangles. Try every legal size.",
    serial(range(3, 101)),
    exhausted="All 98 polygon sizes are covered.",
)
def angles(s):
    return (int(s) - 2) * 180


@task(
    145,
    "Apply strict cutoffs with values near both boundaries and across the three bands.",
    serial(
        [
            0,
            1,
            9,
            90,
            119,
            1190,
            1195,
            1196,
            1197,
            1198,
            1199,
            1200,
            1201,
            1202,
            1203,
            1204,
            1205,
            1674,
            2479,
            2796,
            2797,
            2798,
            2799,
            2800,
            2801,
            2802,
            2803,
            2804,
            2805,
            3999,
            4095,
            4206,
            4207,
            4208,
        ]
    ),
)
def contest(s):
    r = int(s)
    return "ABC" if r < 1200 else ("ARC" if r < 2800 else "AGC")


@task(
    147,
    "Compare the pan sums with ties, adjacent sums and permutations at the endpoints.",
    serial(
        [line(i, j, j, i) for i in (1, 2, 9, 10) for j in (1, 2, 9, 10)]
        + [line(j, 10, 1, 10) for j in (2, 3, 10)]
        + [line(1, 10, j, 10) for j in (2, 3, 10)]
    ),
)
def balance(s):
    a, b, c, d = ints(s)
    return "Left" if a + b > c + d else ("Right" if a + b < c + d else "Balanced")


@task(
    153,
    "Check all five vowels. Omit each in turn, or place the last one at the very end.",
    serial(
        "10000\n" + "b" * 9995 + w
        for w in [
            "aeiou",
            "aeioy",
            "ueioz",
            "uaiop",
            "oaeul",
            "eaiuz",
            "bbbbb",
            "uoeia",
        ]
    ),
)
def vowels(s):
    return "YES" if set("aeiou") <= set(s.split()[1]) else "NO"


@task(
    156,
    "Subtract the total number of days, capped below at minus one. Vary the slack around zero.",
    serial(
        line(n, len(v)) + "\n" + line(*v)
        for n, v in [(1000000, [100] * 9999 + [m]) for m in (1, 99, 100, 101, 10000)]
        + [(1, [1] * 10000), (1000000, [10000] * 10000)]
    ),
)
def vacation(s):
    n, m, *a = ints(s)
    return max(-1, n - sum(a))


@task(
    162,
    "Sum the odd numbers as a square, then halve the even arguments recursively. Probe powers of two and the numerical limit.",
    serial(
        [
            group(10**9 - i * 1234 for i in range(50)),
            group((1 << i) + j for i in range(14, 30) for j in (-1, 0, 1)),
            group([1, 2, 3, 999999937, 10**9, 8388608, 123456789, 987654321]),
        ]
    ),
)
def odd_part(s):
    answers = []
    for x in ints(s)[1:]:
        total = 0
        while x:
            total += ((x + 1) // 2) ** 2
            x //= 2
        answers.append(total)
    return lines(answers)


def graph(n, k, test):
    return lines(
        [
            line(n, k),
            *(line(*(int(i != j and test(i, j)) for j in range(n))) for i in range(n)),
        ]
    )


@task(
    168,
    "Power the adjacency matrix modulo one billion and seven. Include a dense digraph, cycle, acyclic graph, and irregular orientations.",
    serial(
        [
            graph(50, 10**18, lambda i, j: True),
            graph(50, 10**18 - 1, lambda i, j: (j - i) % 50 == 1),
            graph(50, 49, lambda i, j: i < j),
            graph(50, 50, lambda i, j: i < j),
            graph(29, 9999999999999, lambda i, j: (i * 13 + j * 53) % 17 < 6),
            graph(2, 10**18, lambda i, j: i == 1),
        ]
    ),
)
def walks(s):
    n, k, *g = ints(s)
    mod = 10**9 + 7
    a = [g[i : i + n] for i in range(0, n * n, n)]
    # Accumulate row totals directly. Only matrix squaring is cubic.
    v = [1] * n
    while k:
        if k % 2:
            v = [sum(x * y for x, y in zip(v, c)) % mod for c in zip(*a)]
        k //= 2
        if k:
            cols = list(zip(*a))
            a = [[sum(map(int.__mul__, r, c)) % mod for c in cols] for r in a]
    return sum(v) % mod


def word(j):
    return "".join(chr(97 + j // (26**i) % 26) for i in range(3, -1, -1))


def chef_election(k):
    names = [word(i) for i in range(10000)]
    countries = [word((i % k) + 12000) for i in range(10000)]
    return lines(
        [
            "10000 100000",
            *(line(w, z) for w, z in zip(names, countries)),
            *reversed(names * 10),
        ]
    )


@task(
    169,
    "Tally the two elections independently. Break ties by the lexicographically first name.",
    serial(
        [
            chef_election(10000),
            chef_election(177),
            chef_election(1),
            "4 8\nAbb All\naAB All\nZZZ aa\naax aa\nAbb\nAbb\naAB\naAB\nZZZ\nZZZ\nZZZ\naax",
            "2 2\nY Z\nZ Y\nZ\nY",
        ]
    ),
)
def votes(s):
    from collections import Counter

    it = iter(s.split())
    n, m = int(next(it)), int(next(it))
    countries = dict((next(it), next(it)) for _ in range(n))
    chefs = Counter(it)
    assert sum(chefs.values()) == m
    by_country = Counter()
    for c, v in chefs.items():
        by_country[countries[c]] += v

    def best(count):
        return min(count, key=lambda x: (-count[x], x))

    return lines([best(by_country), best(chefs)])


@task(
    170,
    "Sort the set union. Bound the number of distinct outputs so that the reference fits the one MiB output limit.",
    serial(
        width(x) + "\n" + width(y)
        for x, y in [
            (range(0, 150000, 2), range(1, 150000, 2)),
            (range(160000), range(160000)),
            (range(10**9 - 95000, 10**9), [10**9]),
            ([0], range(12500, 162500)),
            ([1, 4, 5, 10**9], [0, 4, 6, 10**9]),
        ]
    ),
)
def union(s):
    n, *a = ints(s)
    return lines(sorted(set(a[:n] + a[n + 1 :])))


def recipe(edges):
    return lines(
        [
            "5000",
            *(line(word(i), 1000 - i % 1000) for i in range(5000)),
            len(edges),
            *(line(word(i), word(j)) for i, j in edges),
        ]
    )


@task(
    178,
    "Compute the size and minimum cost of each connected component, then multiply. Test components with a long chain, a hub and no connections.",
    serial(
        [
            recipe([(i, i + 1) for i in range(1000)]),
            recipe([(999, i) for i in range(1000) if i != 999] + [(999, 1000)]),
            recipe([]),
            recipe([(i, 4999 - i) for i in range(1000)]),
            recipe([(i, j) for i in range(45) for j in range(i + 1, 45)]),
        ]
    ),
)
def ingredients(s):
    it = iter(s.split())
    value = dict((next(it), int(next(it))) for _ in range(int(next(it))))
    edges = {x: [] for x in value}
    for _ in range(int(next(it))):
        u, v = next(it), next(it)
        edges[u].append(v)
        edges[v].append(u)
    seen = set()
    total = 0
    for x in value:
        if x in seen:
            continue
        seen.add(x)
        stack = [x]
        size = 0
        cost = value[x]
        while stack:
            u = stack.pop()
            size += 1
            cost = min(cost, value[u])
            for v in edges[u]:
                if v not in seen:
                    seen.add(v)
                    stack.append(v)
        total += size * cost
    return total


@task(
    179,
    "Deduplicate separately in first-occurrence order. Limit each line to 100,000 characters under both possible readings.",
    serial(
        [
            group([line(*[word(i) for i in range(19990)]), "b a c b b a c a"]),
            group([line(*(["x", "y"] * 24990)), "x y x z y", "z y z y"]),
            group(line(*(word(i % j) for i in range(196))) for j in range(1, 101)),
            group(["y" * 99970, "m m n a b mn a m n b"]),
        ]
    ),
)
def subjects(s):
    return lines(" ".join(dict.fromkeys(row.split())) for row in s.splitlines()[1:])


@task(
    189,
    "Each number appears in half the subsets. Cover all input sizes in a single batch and repeat the largest size.",
    serial(
        [
            group(range(42, 0, -1)),
            group([42] * 42),
            group([1, 42] * 21),
            group([41, 40, 39, 37, 31, 29]),
        ]
    ),
)
def power_set(s):
    return lines((n * (n + 1) // 2) << (n - 1) for n in ints(s)[1:])


@task(
    190,
    "Select the unmatched element in each of the three possible positions.",
    serial(
        line(*t)
        for a, b in [
            (-100, 100),
            (100, -100),
            (0, 100),
            (0, -100),
            (-99, -100),
            (100, 99),
            (56, 0),
        ]
        for t in [(a, a, b), (a, b, a), (b, a, a)]
    ),
)
def singleton(s):
    a, b, c = ints(s)
    return a ^ b ^ c


def books(a, b, k):
    return lines([line(len(a), len(b), k), line(*a), line(*b)])


@task(
    193,
    "For each feasible prefix on A, find the longest compatible prefix on B by binary search. Test the first unaffordable book and ties.",
    serial(
        [
            books([1] * 200000, [1] * 200000, 400000),
            books([10**9] * 200000, [10**9] * 200000, 10**9 - 1),
            books([4] + [1] * 199999, [3] * 200000, 200004),
            books([8, 3] * 100000, [11, 1] * 100000, 1000001),
            books([10**9], [10**9] + [1] * 199999, 10**9),
            books([1] * 199999 + [999000000], [1], 200000),
        ]
    ),
)
def reading(s):
    from itertools import accumulate
    from bisect import bisect_right

    n, m, k, *v = ints(s)
    other = list(accumulate(v[n:], initial=0))
    best = 0
    for i, t in enumerate(accumulate(v[:n], initial=0)):
        if t > k:
            break
        best = max(best, i + bisect_right(other, k - t) - 1)
    return best


@task(
    194,
    "Use integer powers of three as the maximum capacity of a given number of weighings. Test adjacent values around powers of three.",
    serial(
        [
            group(3**i + j for i in range(1, 9) for j in (-1, 0, 1)),
            group(10000 - i for i in range(30)),
            group([1, 2, 3, 4, 9, 10, 27, 728, 729, 730, 6560, 6561, 6562, 10000]),
        ]
    ),
)
def weighing(s):
    answers = []
    for v in ints(s)[1:]:
        power, j = 1, 0
        while power < v:
            power *= 3
            j += 1
        answers.append(j)
    return lines(answers)


@task(
    195,
    "Take the exact triangular number, including large odd and even arguments.",
    serial(
        [
            group(10**8 - i for i in range(10)),
            group([1, 99999999] * 5),
            group([12345678, 7654321, 99999991, 10**8]),
        ]
    ),
)
def stickers(s):
    return lines(n * (n + 1) // 2 for n in ints(s)[1:])


@task(
    203,
    "Use the finite geometric sum, with the constant sequence handled separately. No explicit upper limit is given, so use moderate positive integers.",
    serial(
        lines((a, n))
        for a, n in [
            (1, 100),
            (2, 23),
            (2, 30),
            (9, 9),
            (10, 9),
            (7, 10),
            (3, 16),
            (999, 3),
            (99, 4),
            (11, 6),
            (19, 2),
        ]
    ),
)
def series(s):
    a, n = ints(s)
    return n if a == 1 else a * (a**n - 1) // (a - 1)


@task(
    205,
    "Count and order ASCII capitals only. Probe punctuation, mixed case and both sort directions.",
    serial(
        [
            group(["zyXBA!3?Zb" * 10000 + " 100", "qWe3UIOaXX" * 10000 + " 99"]),
            group("qwertyu123" * 10000 + " " + str(i) for i in (1, 100)),
            group(
                "ZYXWVUTSRQPONMLKJIHGFEDCBA" * 50 + " " + str(j % 101)
                for j in range(500)
            ),
            group(["a0B.Za!ZZ^#4 100", "@?[X{zY}?A~ 99", "xy.!AxA 0", "1+z^_ 42"]),
        ]
    ),
)
def capitals(s):
    from collections import Counter

    result = []
    it = iter(s.split())
    for _ in range(int(next(it))):
        w, n = next(it), int(next(it))
        freq = Counter(c for c in w if "A" <= c <= "Z")
        result.append(
            "".join(c * freq[c] for c in sorted(freq, reverse=bool(n % 2))) or "NULL"
        )
    return lines(result)


@task(
    208,
    "Check both arithmetic operations on every legal ordered pair.",
    serial(line(a, b) for a in range(1, 16) for b in range(1, 16)),
    exhausted="All 225 ordered pairs are covered.",
)
def fifteen(s):
    a, b = ints(s)
    return "+" if a + b == 15 else ("*" if a * b == 15 else "x")


@task(
    210,
    "Compare the two integers adjacent to the real-valued minimizer of the squared error.",
    serial(
        width(a)
        for a in [
            [100] * 100,
            [1] * 100,
            [1, 100] * 50,
            [1] * 49 + [100] * 51,
            [99] * 98 + [1, 2],
            list(range(1, 101)),
            [1, 1, 1, 3, 10, 100],
            [1, 2, 99, 100, 100],
            [2, 99, 100, 100],
        ]
    ),
)
def meeting(s):
    n, *a = ints(s)
    u = sum(a) // n
    return min(sum((v - t) ** 2 for v in a) for t in [u, u + 1])


@task(
    217,
    "Count two-cycles once. Test a single long cycle, disjoint pairs, and many edges incident on a single vertex.",
    serial(
        width(a)
        for a in [
            [*range(2, 100001), 1],
            [1 + (j ^ 1) for j in range(100000)],
            [100000] * 99999 + [1],
            [2, 3, 1] + [3] * 99997,
            [*range(2, 99999), 1, 100000, 99999],
        ]
    ),
)
def rabbits(s):
    n, *v = ints(s)
    assert len(v) == n and all(i != x and 1 <= x <= n for i, x in enumerate(v, 1))
    return sum(1 for i, x in enumerate(v, 1) if i < x and v[x - 1] == i)


@task(
    221,
    "Sort the sticks. Fix the longest and sweep two indices over the others. Include equality in the degenerate cases only.",
    serial(
        width(a)
        for a in [
            [1000] * 2000,
            [1] * 1000 + [2] * 1000,
            [1, 999, 1000, 500] * 500,
            [*range(1, 1001), *range(1000, 0, -1)],
            [500] * 1998 + [999, 1000],
            [1, 1, 2, 2, 3, 4, 5, 5, 6, 10, 11, 16, 18, 20],
        ]
    ),
)
def triangles(s):
    n, *a = ints(s)
    a.sort()
    result = 0
    for j in range(2, n):
        left, right = 0, j - 1
        while left < right:
            if a[left] + a[right] > a[j]:
                result += right - left
                right -= 1
            else:
                left += 1
    return result


@task(
    223,
    "Sum the two smallest order statistics. Match the stated test count and size combinations.",
    serial(
        [
            group(width([10**6 - i, 10**6]) for i in range(100000)),
            group(
                width([9, 8, 7, 5, 4, 5, 7, i % 100 + 1, 3, 3]) for i in range(100000)
            ),
            group(width([10**6] * 98 + [2 + i, 2 + i]) for i in range(1000)),
            group(width([10**6] * 99998 + [i + 1, i + 2]) for i in range(10)),
            group(width(range(100000 - i, 0, -1)) for i in range(10)),
        ]
    ),
)
def minsum(s):
    it = iter(ints(s))
    result = []
    for _ in range(next(it)):
        n = next(it)
        best = second = 10**9
        for _ in range(n):
            x = next(it)
            if x < best:
                second, best = best, x
            elif x < second:
                second = x
        result.append(best + second)
    return lines(result)


@task(
    225,
    "Use exact LCM arithmetic, reducing modulo one billion and seven only at the end. Test repetitions after a large partial LCM.",
    serial(
        [
            group(width(range(9001 - 1000 * i, 10001 - 1000 * i)) for i in range(10)),
            group(
                width(a)
                for a in [
                    [10000] * 1000,
                    [1] * 1000,
                    [8192, 6561, 3125, 2401] * 250,
                    [*range(1, 501)] * 2,
                ]
            ),
            group(
                [
                    width([9991, 9973, 9949, 9931, 9973, 9973, 9991, 9991]),
                    width(range(1, 1001)),
                ]
            ),
        ]
    ),
)
def periods(s):
    from math import lcm

    it = iter(ints(s))
    result = []
    for _ in range(next(it)):
        n = next(it)
        result.append(lcm(*[next(it) for _ in range(n)]) % 1000000007)
    return lines(result)


@task(
    229,
    "For each distinct lower bound on the second coordinate, find the longest feasible sorted prefix of first coordinates. Use few distinct bounds for the large cases.",
    serial(
        [
            group(["100000 100000"] * 300000),
            group(["100000 99999"] * 299997 + ["1 99999"] * 3),
            group(["2 10"] * 100000 + ["19 10"] * 100000 + ["1 1"] * 100000),
            group(["101 100"] * 1000 + ["1 100"]),
            group(line(1 + (k * 313) % 997, 1 + (k * 577) % 997) for k in range(1000)),
            group(["2 1"] * 999),
        ]
    ),
)
def selection(s):
    it = iter(ints(s))
    pairs = sorted((next(it), next(it)) for _ in range(next(it)))
    best = 0
    for t in {b for a, b in pairs}:
        n = total = 0
        for a, b in pairs:
            if b >= t:
                n += 1
                total += a
                if total > n * t:
                    break
                best = max(best, n)
    return best


@task(
    238,
    "Check membership in the three specified ages. Try every allowed age.",
    serial(range(1, 10)),
    exhausted="Every age from 1 to 9 was already covered.",
)
def festival(s):
    return "YES" if int(s) in {3, 5, 7} else "NO"
