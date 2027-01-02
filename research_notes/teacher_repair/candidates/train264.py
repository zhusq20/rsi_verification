# Minimum cost of the processed suffix with outgoing carry 0 or 1.
exact, extra = 0, 10**9
for ch in reversed(input().strip()):
    d = int(ch)
    exact, extra = min(exact + d, extra + d + 1), min(exact + 10 - d, extra + 9 - d)
print(min(exact, extra + 1))
