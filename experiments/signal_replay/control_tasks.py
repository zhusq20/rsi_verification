"""Extra constructed cases for newly passing W/U/M questions. Keep the earlier frame closed."""

from legal_cases import Check

REGISTRY: dict[str, Check] = {}


def task(key, reason, inputs):
    def add(f):
        assert key not in REGISTRY
        REGISTRY[key] = Check(reason, list(inputs), f)
        return f

    return add


# Each small board has one origin in every row and column. Multiple datasets
# in one file test the terminating zero and reinitialization between puzzles.
def puzzles():
    from legal_cases import lines

    boards = []
    for a, b, c, d in [
        (1, 2, 3, 4),
        (2, 4, 3, 2),
        (1, 1, 1, 1),
        (7, 2, 10, 5),
        (9, 1, 12, 15),
    ]:
        base = [[-a - b, a, b], [c, -d, d], [1, 2, -3 - c]]
        for v in (0, 1, -1):
            changed = [row[:] for row in base]
            changed[0][0] += v
            if v == -1:
                changed[2][2] -= v
            boards.append(changed)
    boards.extend(
        [
            [[-3, 1, 1, 1], [1, -3, 1, 1], [1, 1, -3, 1], [1, 1, 1, -3]],
            [[-3, 1, 1, 1], [1, -3, 1, 1], [1, 1, -3, 1], [1, 1, 1, -4]],
        ]
    )

    def dataset(g):
        return lines(len(g), *g)

    for g in boards:
        yield dataset(g) + "0\n"
    for i in (0, 3, 8, 13):
        yield "".join(dataset(g) for g in boards[i : i + 4]) + "0\n"


@task(
    "train1708",
    "Enumerate simple orthogonal paths of the prescribed positive sum from each origin and solve the resulting exact cover.",
    puzzles(),
)
def puzzle_answer(x):
    from functools import lru_cache
    from legal_cases import ints

    values = iter(ints(x))

    def solve(n):
        a = [next(values) for _ in range(n * n)]
        starts = [i for i, v in enumerate(a) if v < 0]
        assert 3 <= n <= 8 and all(1 <= abs(v) <= 50 for v in a)
        assert len({u // n for u in starts}) == len({u % n for u in starts}) == n
        if sum(a) != 0:
            return False
        adjacent = [[] for _ in a]
        for i in range(n * n):
            for j in range(n * n):
                if a[j] > 0 and abs(i // n - j // n) + abs(i % n - j % n) == 1:
                    adjacent[i].append(j)
        paths = []
        for k in starts:
            possible = set()
            todo = [(k, -a[k], 1 << k)]
            seen = set()
            while todo:
                i, rem, mask = todo.pop()
                if not rem:
                    possible.add(mask)
                    continue
                if (i, mask) in seen:
                    continue
                seen.add((i, mask))
                for j in adjacent[i]:
                    if a[j] <= rem and not (mask >> j) & 1:
                        todo.append((j, rem - a[j], mask | (1 << j)))
            if not possible:
                return False
            paths.append(sorted(possible))
        paths.sort(key=len)

        @lru_cache(None)
        def cover(i, used):
            if i == len(paths):
                return used == (1 << len(a)) - 1
            return any(cover(i + 1, used | p) for p in paths[i] if not p & used)

        return cover(0, 0)

    ans = []
    while n := next(values):
        ans.append("YES" if solve(n) else "NO")
    assert not list(values)
    return "\n".join(ans)
