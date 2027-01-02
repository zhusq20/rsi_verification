"""Check multiple allowed outputs in the parent, keeping execution isolated."""

from collections import Counter


def coloring(x, tokens):
    if not tokens or len(tokens) > 500 * 500 + 1:
        return False
    k = int(x)
    # Validate ASCII integers first. The sandbox also caps the total output size.
    if any(len(t) > 8 or not t.isdigit() for t in tokens):
        return False
    n, *grid = map(int, tokens)
    if not 1 <= n <= 500 or len(grid) != n * n or set(grid) != set(range(1, k + 1)):
        return False
    seen = {}
    for idx, t in enumerate(grid):
        i, j = divmod(idx, n)
        values = Counter(
            grid[(a % n) * n + (b % n)]
            for a, b in [(i - 1, j), (i + 1, j), (i, j - 1), (i, j + 1)]
        )
        if seen.setdefault(t, values) != values:
            return False
    return True


def different_color(x, tokens):
    n, m, *a = map(int, x.split())
    ds = a[:n]
    edges = [(u - 1, v - 1) for u, v in zip(a[n::2], a[n + 1 :: 2])]
    if not tokens:
        return False

    def asbytes(z):
        return z if isinstance(z, bytes) else z.encode()

    if asbytes(tokens[0]) == b"-1":
        # On a shortest path to an opposite color, the first neighbor is
        # opposite at the same or lower distance, or strictly closer if
        # same-colored. A strict local minimum is therefore impossible.
        # Conversely contract equal-D components. In each local-minimum
        # component use a spanning tree. Attach each remaining component
        # to one lower vertex and color the forest bipartitely. Every
        # vertex sees a lower or equal opposite neighbor. Edge weights
        # max(D_u,D_v) then witness feasibility.
        neighbors = [[] for _ in range(n)]
        for i, j in edges:
            neighbors[i].append(ds[j])
            neighbors[j].append(ds[i])
        return len(tokens) == 1 and any(
            min(row) > ds[j] for j, row in enumerate(neighbors)
        )
    if len(tokens) != m + 1:
        return False
    s = asbytes(tokens[0])
    if len(s) != n or set(s) != set(b"BW"):
        return False
    d = [[0 if i == j else 10**18 for i in range(n)] for j in range(n)]
    for (i, j), t in zip(edges, tokens[1:]):
        t = asbytes(t)
        if len(t) > 14 or not t.isdigit() or not 1 <= int(t) <= 10**9:
            return False
        d[i][j] = d[j][i] = int(t)
    for k in range(n):
        for row in d:
            for j in range(n):
                row[j] = min(row[j], row[k] + d[k][j])
    return all(
        min(row[j] for j in range(n) if s[i] != s[j]) == ds[i]
        for i, row in enumerate(d)
    )


def distance_grid(x, tokens):
    h, w, d = map(int, x.split())
    if len(tokens) != h:
        return False
    grid = [t if isinstance(t, bytes) else t.encode() for t in tokens]
    if any(len(r) != w or not set(r) <= set(b"RYGB") for r in grid):
        return False
    for i in range(h):
        for j in range(w):
            for u in range(i, min(h, i + d + 1)):
                span = d - (u - i)
                for v in (j - span, j + span):
                    if 0 <= v < w and grid[u][v] == grid[i][j]:
                        return False
    return True


VALIDATORS = {
    "train2711": coloring,
    "train3983": different_color,
    "train4312": distance_grid,
}


class ExpectedOutput:
    """Adapt a semantic predicate to the existing expected.encode().split() interface.

    The existing private runner reads the program's output file as a list
    of byte tokens. Python list equality delegates comparison to this
    object. No candidate code executes in this process.
    """

    def __init__(self, test, check):
        self.test = test
        self.check = check

    def encode(self):
        return self

    def split(self):
        return self

    def __eq__(self, tokens):
        return isinstance(tokens, list) and self.check(self.test, tokens)
