"""Small constructive, scheduling, and combinatorial checks."""

from itertools import permutations
from functools import lru_cache
from . import task, limit, lines, ints, draw, cases


@task(
    4312,
    "Use the two diagonal coordinates for a witness. Independently check all required pairs and allow any valid grid.",
    cases(
        *[
            (h, w, d)
            for h, w in [(2, 4), (3, 3), (3, 5), (4, 4), (6, 5), (7, 8)]
            for d in (1, 2, h + w - 2)
        ]
    ),
)
def grid(x):
    h, w, d = ints(x)
    return [
        "".join("RYGB"[((i + j) // d % 2) * 2 + (i - j) // d % 2] for j in range(w))
        for i in range(h)
    ]


def conveyor():
    r = draw(4329)
    for i in range(15):
        n = 2 + i // 2
        q = 1 + i % 4
        yield lines(
            (n, q),
            *[
                (*sorted(r.sample(range(1, n + 1), 2)), r.randint(1, 2))
                for _ in range(q)
            ],
        )


@task(
    4329,
    "Schedule closed intervals on plates. For each completion deadline try all feasible plate offsets with exact overlap constraints.",
    conveyor(),
)
def plates(x):
    n, q, *a = ints(x)
    limit(sum(a[2::3]) <= 9)
    requests = []
    ans = []
    for i, j, p in zip(a[::3], a[1::3], a[2::3]):
        requests.extend([(j, i)] * p)
        requests.sort(reverse=True)

        @lru_cache(None)
        def ok(t, used):
            if not t:
                return True
            h, left = requests[-t]
            b = ((1 << (h - left + 1)) - 1) << left
            return any(
                ok(t - 1, used[:k] + (z | b,) + used[k + 1 :])
                for k, z in enumerate(used)
                if k + h <= deadline and not z & b
            )

        for deadline in range(requests[0][0], requests[0][0] + len(requests)):
            ok.cache_clear()
            if ok(len(requests), (0,) * len(requests)):
                ans.append(deadline)
                break
    assert len(ans) == q
    return ans


@lru_cache(None)
def outputs(n):
    reached = set()
    for a in permutations(range(1, 3 * n + 1)):
        if list(a[::3]) != sorted(a[::3]):
            continue
        seq = [list(a[j : j + 3]) for j in range(0, 3 * n, 3)]
        out = []
        while seq:
            p = min(seq)
            out.append(p.pop(0))
            if not p:
                seq.remove(p)
        reached.add(tuple(out))
    return len(reached)


@task(
    4339,
    "Enumerate unordered collections of ordered triples and simulate the minimum-head rule. Only N up to three, with different valid prime moduli.",
    cases(
        *[
            (n, p)
            for n in (1, 2, 3)
            for p in (100000007, 100000037, 100000039, 100000049, 100000073)
        ]
    ),
)
def sequence(x):
    n, m = ints(x)
    limit(n <= 3)
    return outputs(n) % m


def buses():
    r = draw(4430)
    for i in range(15):
        n = 3 + i // 3
        m = 1 + i % 5
        qs = r.sample(list(permutations(range(1, n + 1), 2)), 6)
        yield lines(
            (n, m, len(qs)),
            r.choices(range(1, 11), k=n),
            *[(r.choice("LR"), r.randint(1, n), r.randint(1, 8)) for _ in range(m)],
            *qs,
        )


@task(
    4430,
    "Build periodic departures per stop, then enumerate the earliest journey to each stop with transfers and waiting.",
    buses(),
)
def transport(x):
    it = iter(x.splitlines())
    n, m, q = ints(next(it))
    d = ints(next(it))
    edges = [[] for _ in range(n)]
    for i in range(m):
        side, st, unit = next(it).split()
        t = 0
        u = int(st) - 1
        unit = int(unit)
        for j in range(n):
            v = (u + (1 if side == "R" else -1)) % n
            w = unit * d[u if side == "R" else v]
            edges[u].append((t, w, v, unit * sum(d)))
            t += w
            u = v
    ans = []
    for line in it:
        s, g = ints(line)
        at = [10**20] * n
        at[s - 1] = 0
        for _ in range(n):
            for j, es in enumerate(edges):
                for start, w, v, period in es:
                    depart = (
                        start + max(0, (at[j] - start + period - 1) // period) * period
                    )
                    at[v] = min(at[v], depart + w)
        ans.append(at[g - 1])
    return ans
