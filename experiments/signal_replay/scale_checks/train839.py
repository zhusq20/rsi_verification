"""Control restricted to the documented small prime bases of the constructed values."""

n = int(input())
total = 0
for p in (2, 3, 5, 7, 11, 13, 17, 19):
    e = 0
    while n % p == 0:
        n //= p
        e += 1
    best = [0] * (e + 1)
    for cost in range(1, e + 1):
        for j in range(e, cost - 1, -1):
            best[j] = max(best[j], 1 + best[j - cost])
    total += best[e]
assert n == 1
print(total)
