a, b, c, x, y = map(int, input().split())
# Linear between successive breakpoints in the number of AB pairs.
print(min(2 * c * k + a * max(0, x - k) + b * max(0, y - k) for k in (0, x, y)))
