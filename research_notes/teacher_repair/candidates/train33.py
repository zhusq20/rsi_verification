n = int(input())
board = [input() for _ in range(n)]
# Each source bit is propagated down and right. Sum reachable
# source weights by their four binary digits, counting a source once.
above = [0] * n
masks = [0] * 4
total = 0
for i, row in enumerate(board):
    left = 0
    for j, ch in enumerate(row):
        if ch == '#':
            above[j] = left = 0
            continue
        value = int(ch)
        sources = left | above[j]
        total += value * sum((sources & mask).bit_count() << b for b, mask in enumerate(masks))
        bit = 1 << (i * n + j)
        above[j] = left = sources | bit
        for b in range(4):
            if value >> b & 1:
                masks[b] |= bit
print(total)
