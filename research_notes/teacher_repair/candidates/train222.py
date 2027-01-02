import sys

read = sys.stdin.buffer.readline
n, m, p = map(int, read().split())
back = [[] for _ in range(n + 1)]
edges = []
for _ in range(m):
    a, b, c = map(int, read().split())
    back[b].append(a)
    edges.append((a, b, c - p))
queue = [n]
live = {n}
for v in queue:
    for w in back[v]:
        if w not in live:
            live.add(w)
            queue.append(w)
edges = [(a, b, c) for a, b, c in edges if b in live]


def solve():
    score = [None] * (n + 1)
    score[1] = 0
    for _ in range(len(live)):
        changed = False
        for a, b, c in edges:
            if score[a] is None:
                continue
            value = score[a] + c
            if score[b] is None or score[b] < value:
                score[b] = value
                changed = True
        if not changed:
            return max(score[n], 0)
    return -1


print(solve())
