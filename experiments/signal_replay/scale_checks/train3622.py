"""Positive control for deleting one item from each rank."""

import sys

n = int(input())
seq = list(map(int, input().split()))
order = sorted(range(n), key=seq.__getitem__)
answer = [""] * n
for j, i in enumerate(order):
    answer[i] = str(seq[order[n // 2 - int(j >= n // 2)]])
sys.stdout.write("\n".join(answer) + "\n")
