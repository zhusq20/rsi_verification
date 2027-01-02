"""Check the constructed layouts by exact enumeration on their tiny components."""

import sys
from itertools import combinations

n, k = map(int, input().split())
edges = [set() for _ in range(n)]
lookup = {}
for i in range(n):
    x, y = map(int, sys.stdin.readline().split())
    for a in range(x - 1, x + 2):
        for b in range(y - 1, y + 2):
            if (a, b) in lookup:
                j = lookup[a, b]
                edges[i].add(j)
                edges[j].add(i)
    lookup[x, y] = i
comp = [None] * n
free = []
for i in range(n):
    if comp[i] is not None:
        continue
    remaining = [i]
    vertices = set()
    while remaining:
        j = remaining.pop()
        if j in vertices:
            continue
        vertices.add(j)
        remaining.extend(edges[j])
    assert len(vertices) <= 3
    for j in vertices:
        comp[j] = len(free)
    free.append(vertices)


def cap(nodes):
    for r in range(len(nodes), -1, -1):
        if any(
            all(j not in edges[i] for i, j in combinations(subset, 2))
            for subset in combinations(nodes, r)
        ):
            return r
    return 0


global_cap = sum(map(cap, free))
if global_cap < k:
    print(-1)
else:
    chosen = []
    for i, c in enumerate(comp):
        if i not in free[c]:
            continue
        global_cap -= cap(free[c])
        free[c].remove(i)
        keep = free[c] - edges[i]
        if 1 + cap(keep) + global_cap >= k:
            free[c] = keep
            chosen.append(i + 1)
            k -= 1
        global_cap += cap(free[c])
        if not k:
            break
    assert k == 0
    print(*chosen, sep="\n")
