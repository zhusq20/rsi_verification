"""Large rank statistics, bounded tree traversals and repeated palindromes."""

from collections import Counter
from random import Random
from .numbers import line, out


def ranked(s, h):
    # Group decimal substrings by their lengths after dropping leading zeros.
    # A nonzero digit after z zeros can be the first significant digit for
    # z+1 different starting positions. A run of zeros also gives zero values.
    n = len(s)
    weights = [0] * n
    zeros = 0
    prior = 0
    for i, c in enumerate(s):
        if c == "0":
            prior += 1
            zeros += prior
        else:
            weights[i] = prior + 1
            prior = 0
    if h <= zeros:
        return "0"
    h -= zeros
    count = sum(weights)
    for k in range(1, n + 1):
        if h <= count:
            # The large cases have small k, few starts or one repeated digit.
            if len(set(s)) == 1:
                return s[:k]
            assert min(k, n - k + 1) <= 100
            choices = sorted(
                (s[i : i + k], w) for i, w in enumerate(weights[: n - k + 1]) if w
            )
            for v, w in choices:
                h -= w
                if h <= 0:
                    return v
            raise AssertionError(h)
        h -= count
        count -= weights[n - k]
    raise AssertionError(n)


def digits():
    rng = Random(1658)
    rnd = "".join(rng.choices("0123456789", k=100000))
    for name, s, h in (
        ("tied-zeros", "0011010100090900130100", 76),
        ("near-maximum", "00950108420942113461909874", 346),
        ("patterns", "41420000414200004142", 119),
        ("single", "0" * 100000, 5000050000),
        ("last", "9" * 100000, 5000050000),
        ("middle", "7" * 100000, 2730041151),
        ("suffix", rnd, 5000050000),
        ("short", rnd, 450000),
        ("leading-zeros", "0" * 99993 + "7090023", 5000049900),
    ):
        n = len(s)
        assert (
            1 <= n <= 100000
            and 1 <= h <= n * (n + 1) // 2
            and all(c in "0123456789" for c in s)
        )
        val = ranked(s, h)
        if n <= 100:
            assert val == str(
                sorted(int(s[i:j]) for i in range(n) for j in range(i + 1, n + 1))[
                    h - 1
                ]
            )
        yield name, line((n, h)) + out(s), out(val)


def trees():
    rng = Random(2154)

    def traverse(t):
        if t is None:
            return [], [], []
        v, a, b = t
        x, y, z = traverse(a)
        p, q, r = traverse(b)
        return [v] + x + p, y + [v] + q, z + r + [v]

    for i, kind in enumerate(
        (
            "left",
            "right",
            "zigzag",
            "mid",
            "random",
            "random",
            "random",
            "random",
            "random",
            "random",
        )
    ):
        n = (40, 39, 40, 40, 7, 13, 21, 37, 39, 40)[i]
        ids = list(range(1, n + 1))
        rng.shuffle(ids)

        def make(a, d):
            if not a:
                return None
            j = {
                "left": len(a) - 1,
                "right": 0,
                "zigzag": 0 if d % 2 else len(a) - 1,
                "mid": len(a) // 2,
            }.get(kind, rng.randrange(len(a)))
            return a[j], make(a[:j], d + 1), make(a[j + 1 :], d + 1)

        pre, ino, post = traverse(make(ids, 0))
        assert all(sorted(v) == list(range(1, n + 1)) for v in (pre, ino, post))
        assert ino == ids
        yield f"{kind}-{i}", out(n) + line(pre) + line(ino), line(post)


def palindrome_pairs(s, t):
    def brute(z):
        return Counter(
            z[i:j]
            for i in range(len(z))
            for j in range(i + 1, len(z) + 1)
            if z[i:j] == z[i:j][::-1]
        )

    a, b = brute(s), brute(t)
    return sum(c * b[k] for k, c in a.items())


def palindromes():
    rng = Random(3657)
    a = "".join(rng.choices("ABCDEFG", k=77))
    b = "".join(rng.choices("ABCDEFG", k=82))
    for name, s, t in (
        ("mixed", "BAABABCBA", "BCBAABACABA"),
        ("unequal", "ABCBA", "ABA"),
        ("random", a, b),
    ):
        yield name, out(s) + out(t), out(palindrome_pairs(s, t))
    # Exact counts by palindrome length, including coincident occurrences.
    for n, m in ((50000, 50000), (12341, 49893)):
        value = sum((n - j + 1) * (m - j + 1) for j in range(1, min(n, m) + 1))
        yield "uniform-" + str(m), out("D" * n) + out("D" * m), out(value)
    yield "disjoint", out("XYZ" * 16666) + out("Q" * 50000), out(0)
    # In ABAB..., only odd lengths are palindromes. With even word length
    # there are equally many starts on the two letters for each odd length.
    val = sum(2 * k * k for k in range(1, 25001))
    yield "alternating", out("AB" * 25000) + out("BA" * 25000), out(val)
    # No adjacent equal symbols and no matching endpoints at distance two.
    # Thus neither string has any palindrome of length greater than one.
    val = 3 * 16666 * 16666
    yield "short-only", out("ABC" * 16666) + out("CAB" * 16666), out(val)


def game():
    rng = Random(3360)
    tests = [
        (100, 1, 100),
        (100, 1, 99),
        (100, 2, 100),
        (100, 99, 100),
        (100, 98, 100),
        (4, 3, 4),
    ]
    for n in (6, 7, 13, 21, 39, 59, 97, 99, 100):
        for _ in range(3):
            a, b = sorted(rng.sample(range(1, n + 1), 2))
            tests.append((n, a, b))
    for n, a, b in sorted(set(tests)):
        assert 2 <= n <= 100 and 1 <= a < b <= n
        yield (
            f"board-{n}-{a}-{b}",
            line((n, a, b)),
            out("Alice" if (b - a) % 2 == 0 else "Borys"),
        )
