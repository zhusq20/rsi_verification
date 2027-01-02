import heapq
import sys

read = sys.stdin.buffer.readline
n, q = map(int, read().split())
n *= 2
a = list(map(int, read().split()))
b = list(map(int, read().split()))
# First and last positions must agree. An even number of internal
# mismatches suffices: alternate their signs, and use a mountain
# (all opens then all closes) on the matching positions.
total = a[0] + a[-1] + sum(map(max, a[1:-1], b[1:-1]))
odd = sum(x < y for x, y in zip(a[1:-1], b[1:-1])) % 2
heap = [(abs(a[i] - b[i]), i) for i in range(1, n - 1)]
heapq.heapify(heap)
for _ in range(q):
    i, x, y = map(int, read().split())
    i -= 1
    if 0 < i < n - 1:
        total += max(x, y) - max(a[i], b[i])
        odd ^= (a[i] < b[i]) ^ (x < y)
        heapq.heappush(heap, (abs(x - y), i))
    else:
        total += x - a[i]
    a[i], b[i] = x, y
    while odd and heap[0][0] != abs(a[heap[0][1]] - b[heap[0][1]]):
        heapq.heappop(heap)
    print(total - (heap[0][0] if odd else 0))
