import sys

read = sys.stdin.buffer.readline
mod = 10**9 + 7
n = int(read())
edges = [[] for _ in range(n)]
for _ in range(n - 1):
    u, v = map(int, read().split())
    edges[u - 1].append(v - 1)
    edges[v - 1].append(u - 1)
order, parent = [0], [-1] * n
for v in order:
    for w in edges[v]:
        if w != parent[v]:
            parent[w] = v
            order.append(w)
power = [1]
for _ in range(n):
    power.append(2 * power[-1] % mod)
size = [1] * n
# A white vertex is included unless zero or exactly one of its
# incident components contains a black vertex.
ways = n * (power[n - 1] - 1)
for v in reversed(order[1:]):
    size[parent[v]] += size[v]
    ways -= power[size[v]] + power[n - size[v]] - 2
print(ways * pow(power[n], mod - 2, mod) % mod)
