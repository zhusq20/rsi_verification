n, m = map(int, input().split())
a = list(map(int, input().split()))
answer = max(a[0] - 1, n - a[-1])
for left, right in zip(a, a[1:]):
    answer = max(answer, (right - left) // 2)
print(answer)
