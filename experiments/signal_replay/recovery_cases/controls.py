"""Positive controls for the generated families.

Each function runs with standard input and output in a fresh restricted
Python process. The large input controls for 1658 and 2658 deliberately
exploit known structure. They are not general solvers outside these families.
"""

from collections import Counter, defaultdict, deque
from heapq import heappush, heappop
import sys


def ints():
    return list(map(int, sys.stdin.buffer.readline().split()))


def solve291():
    n, _ = ints()
    locations = ints()
    q = deque(locations)
    t = [-1] * (n + 2)
    for i in locations:
        t[i] = 0
    t[0] = t[-1] = 0
    while q:
        v = q.popleft()
        for w in (v - 1, v + 1):
            if t[w] < 0:
                t[w] = t[v] + 1
                q.append(w)
    print(max(t))


def solve321():
    # Invert over common divisors instead of summing pairs of distinct values.
    def divisors(x):
        d = 1
        while d * d <= x:
            if x % d == 0:
                yield d
                if d * d < x:
                    yield x // d
            d += 1

    n = ints()[0]
    items = ints()
    assert len(items) == n
    sums = defaultdict(int)
    squares = defaultdict(int)
    for x, k in Counter(items).items():
        for a in divisors(x):
            sums[a] += k * x
            squares[a] += k * x * x
    exact = {a: (s * s - squares[a]) // 2 for a, s in sums.items()}
    ans = 0
    for d in sorted(exact, reverse=True):
        val = exact[d]
        if val:
            assert val >= 0 and val % d == 0
            ans += val // d
            for a in divisors(d):
                if a != d:
                    exact[a] -= val
    print(ans % 998244353)


def solve724():
    # Keep only nondominated pairs of used weight and accumulated value.
    n, cap = ints()
    states = {0: 0}
    for _ in range(n):
        v, w = ints()
        old = states.copy()
        for c, t in old.items():
            if c + w <= cap:
                states[c + w] = max(states.get(c + w, 0), t + v)
        best = -1
        for x in sorted(states):
            if states[x] <= best:
                del states[x]
            else:
                best = states[x]
    print(max(states.values()))


solve1527 = solve724


def solve1658():
    n, h = ints()
    s = input()
    assert len(s) == n
    if n <= 200:
        print(sorted(int(s[i:j]) for j in range(1, n + 1) for i in range(j))[h - 1])
        return
    if h == n * (n + 1) // 2:
        print(s.lstrip("0") or "0")
        return
    if len(set(s)) == 1:
        if s[0] == "0":
            print("0")
        else:
            low, high = 1, n
            while low < high:
                m = (low + high) // 2
                if m * (2 * n - m + 1) // 2 >= h:
                    high = m
                else:
                    low = m + 1
            print(s[:low])
        return
    # In the remaining large families the answer has at most seven digits.
    # Enumerate by end index, walking backwards over significant digits.
    histogram = Counter()
    prev = {}
    # Build multiplicities of starting positions from consecutive nonzeros.
    last = -1
    for i, c in enumerate(s):
        if c == "0":
            histogram[0] += i - last
        else:
            prev[i] = i - last
            last = i
    # The short rank has h <= 450,000 and six significant one-digit
    # through six-digit ranges suffice. The zero prefix family needs seven.
    width = 7
    for right in range(1, n + 1):
        v = 0
        u = 1
        for left in range(right - 1, max(-1, right - width - 1), -1):
            digit = ord(s[left]) - 48
            v += digit * u
            u *= 10
            if digit:
                histogram[v] += prev[left]
    for value in sorted(histogram):
        h -= histogram[value]
        if h <= 0:
            print(value)
            return
    raise AssertionError


def solve1950():
    _, _, _, k = ints()
    values = [sorted(ints(), reverse=True) for _ in range(3)]
    q = []
    seen = set()

    def add(t):
        if t not in seen and all(i < len(z) for i, z in zip(t, values)):
            seen.add(t)
            heappush(q, (-sum(z[i] for i, z in zip(t, values)), t))

    add((0, 0, 0))
    for _ in range(k):
        v, (a, b, c) = heappop(q)
        print(-v)
        add((a + 1, b, c))
        add((a, b + 1, c))
        add((a, b, c + 1))


def solve2065():
    n, p, q = ints()
    dp = {(0, 0): 0}
    for _ in range(n):
        a, b, c = ints()
        for (x, y), v in list(dp.items()):
            t = (x + a, y + b)
            if v + c < dp.get(t, 10**6):
                dp[t] = v + c
    print(min((v for (x, y), v in dp.items() if x > 0 and x * q == y * p), default=-1))


def solve2154():
    n = ints()[0]
    pre = iter(ints())
    positions = {x: i for i, x in enumerate(ints())}
    ans = []

    def visit(start, end):
        if start < end:
            root = next(pre)
            p = positions[root]
            assert start <= p < end
            visit(start, p)
            visit(p + 1, end)
            ans.append(root)

    visit(0, n)
    print(*ans)


def solve2189():
    a = ints()[0]
    j = a
    for k in range(1, 361):
        if j % 360 == 0:
            print(k)
            return
        j += a


def solve2221():
    n = ints()[0]
    a = Counter(ints())
    # Pair surplus cards. A single leftover duplicate also costs a distinct
    # card since every operation removes two cards.
    dup = sum(c - 1 for c in a.values())
    print(n - 2 * ((dup + 1) // 2))


def solve2283():
    _, limit = ints()
    a = ints()
    ans = max(0, a[-1] - limit)
    a[-1] -= ans
    for i in range(len(a) - 2, -1, -1):
        take = max(0, a[i] + a[i + 1] - limit)
        a[i] -= take
        ans += take
    print(ans)


def solve2457():
    n, m = ints()
    # Paths to any reachable position can stop sooner on their last
    # crossing. Distances are nondecreasing. Sweep active intervals.
    edges = defaultdict(list)
    for _ in range(m):
        u, v, c = ints()
        edges[u].append((v, c))
    heap = []
    dist = 0
    for i in range(1, n):
        for v, c in edges.get(i, ()):
            heappush(heap, (dist + c, v))
        while heap and heap[0][1] <= i:
            heappop(heap)
        if not heap:
            print(-1)
            return
        dist = heap[0][0]
    print(dist)


def solve2658():
    n, m = ints()
    edges = [tuple(ints()) for _ in range(m)]
    if n > 30:
        if all(u < v for u, v in edges):
            assert m in (n - 1, n * (n - 1) // 2)
            ans = ("same" if v - u == 1 else "diff" for u, v in edges)
            print("\n".join(ans))
            return
        assert m == n and all(v == u % n + 1 for u, v in edges)
        print("diff\n" * n, end="")
        return

    def count(es):
        g = [[] for _ in range(n + 1)]
        h = [[] for _ in g]
        for u, v in es:
            g[u].append(v)
            h[v].append(u)
        seen = set()
        order = []

        def walk(x, d):
            seen.add(x)
            for v in d[x]:
                if v not in seen:
                    walk(v, d)
            if d is g:
                order.append(x)

        for i in range(1, n + 1):
            if i not in seen:
                walk(i, g)
        seen.clear()
        total = 0
        for u in reversed(order):
            if u not in seen:
                total += 1
                walk(u, h)
        return total

    base = count(edges)
    for i, (u, v) in enumerate(edges):
        v = count(edges[:i] + [(v, u)] + edges[i + 1 :])
        print("diff" if base != v else "same")


def solve3360():
    # Retrograde win/loss marking. The two coordinates cannot cross.
    n, a, b = ints()
    available = {}
    result = {}
    q = deque()

    def adjacent(i, j, p):
        if p == 0:
            if i > 1:
                yield i - 1, j, 1
            if i + 1 < j:
                yield i + 1, j, 1
        else:
            if j > i + 1:
                yield i, j - 1, 0
            if j < n:
                yield i, j + 1, 0

    for i in range(1, n):
        for j in range(i + 1, n + 1):
            for p in (0, 1):
                pos = i, j, p
                available[pos] = len(list(adjacent(*pos)))
                if available[pos] == 0:
                    result[pos] = False
                    q.append(pos)
    while q:
        pos = q.popleft()
        i, j, p = pos
        for x, y, _ in adjacent(i, j, 1 - p):
            prev = x, y, 1 - p
            if prev in result:
                continue
            available[prev] -= 1
            if not result[pos] or available[prev] == 0:
                result[prev] = not result[pos]
                q.append(prev)
    print({True: "Alice", False: "Borys", None: "Draw"}[result.get((a, b, 0))])


def solve3385():
    n, k, l2 = ints()

    def label(m):
        adj = [[] for _ in range(n + 1)]
        for _ in range(m):
            x, y = ints()
            adj[x].append(y)
            adj[y].append(x)
        ids = [0] * (n + 1)
        for v in range(1, n + 1):
            if ids[v]:
                continue
            ids[v] = v
            stack = [v]
            while stack:
                for u in adj[stack.pop()]:
                    if not ids[u]:
                        ids[u] = v
                        stack.append(u)
        return ids[1:]

    pairs = list(zip(label(k), label(l2)))
    counts = Counter(pairs)
    print(" ".join(str(counts[x]) for x in pairs))


def solve3418():
    n, m = ints()
    # An odd query degree is impossible in every tree. If all degrees
    # are even it is enough to check a star centered at vertex 1.
    leaves = set()
    for _ in range(m):
        v, w = ints()
        leaves.symmetric_difference_update((v, w))
    leaves.discard(1)
    print("NO" if leaves else "YES")


def solve3657():
    # A palindromic tree shared between texts. Occurrences reaching
    # each longest suffix also count at every palindrome suffix link.
    length = [-1, 0]
    suffix = [0, 0]
    links = [{}, {}]
    cnt = [[0, 0], [0, 0]]
    for t in (0, 1):
        text = "#" + input()
        active = 1

        def find(v, i):
            while text[i - length[v] - 1] != text[i]:
                v = suffix[v]
            return v

        for i in range(1, len(text)):
            c = text[i]
            v = find(active, i)
            if c not in links[v]:
                u = len(length)
                links[v][c] = u
                links.append({})
                cnt.append([0, 0])
                length.append(length[v] + 2)
                suffix.append(1 if v == 0 else links[find(suffix[v], i)][c])
            active = links[v][c]
            cnt[active][t] += 1
    total = 0
    for i in range(len(length) - 1, 1, -1):
        a, b = cnt[i]
        total += a * b
        cnt[suffix[i]][0] += a
        cnt[suffix[i]][1] += b
    print(total)


def solve3989():
    a, b, x = ints()
    half = (x + 499) // 500
    print(half // 2 * min(a, 2 * b) + half % 2 * min(a, b))


def solve4030():
    n = ints()[0]
    vals = [ints() for _ in range(n)]
    required = 0
    for a, b in reversed(vals):
        required = ((a + required + b - 1) // b) * b - a
    print(required)


def solve4514():
    n, m = ints()
    g = [[] for _ in range(n + 1)]
    for _ in range(m):
        u, v = ints()
        g[u].append(v)
    s, t = ints()
    distance = [[-1] * (n + 1) for _ in range(3)]
    distance[0][s] = 0
    q = deque([(s, 0)])
    while q:
        u, i = q.popleft()
        if u == t and not i:
            print(distance[i][u] // 3)
            return
        j = (i + 1) % 3
        for v in g[u]:
            if distance[j][v] < 0:
                distance[j][v] = distance[i][u] + 1
                q.append((v, j))
    print(-1)
