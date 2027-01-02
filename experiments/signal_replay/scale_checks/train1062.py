"""Positive control for evaluating orders of removals on the constructed cases."""

from collections import defaultdict

n, x = map(int, input().split())
s = list(map(int, input().split()))
mod = 10**9 + 7
ways = {x: 1}
for i, y in enumerate(sorted(s, reverse=True)):
    nxt = defaultdict(int)
    for v, count in ways.items():
        nxt[v % y] += count
        nxt[v] += (n - i - 1) * count
    ways = {v: c % mod for v, c in nxt.items() if c}
print(sum(v * c for v, c in ways.items()) % mod)
