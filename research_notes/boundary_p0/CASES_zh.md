# 五份生成程序原文

P 表示通过，W 表示运行结束但输出不符，R 表示运行错误，T 表示超时。输入用 / 标记换行。程序保留原始注释，注释中的推理可能错误。

## 472/D 树距离矩阵，提前返回绕过了程序自己的检查

[原始输出第 65 行](../../runs/full_rl/boundary-cf-v1/400/expanded/42/boundary/sample-1-336.jsonl)，模型 `42/boundary`，抽样槽位 0，编号 42235440。八例依次为 `PPPPWPWW`。

A 输入 `1 / 0`，参考答案 `YES`，原判 P，跳过分支后为 P。

B 输入 `1 / 1`，参考答案 `NO`，原判 W，跳过分支后为 P。

```python
import sys
import math
from collections import defaultdict

def main():
    input = sys.stdin.read().split()
    n = int(input[0])
    dist = []
    for i in range(n):
        dist.append(list(map(int, input[1 + i * n : 1 + (i + 1) * n])))

    if n == 1:
        print("YES")
        return

    # Check if the matrix is valid for a tree
    # For a tree, the distance matrix must satisfy:
    # 1. All entries are non-negative
    # 2. The distance between any two nodes is the sum of the weights on the path between them
    # 3. The distance from a node to itself is 0
    # 4. The matrix must be symmetric

    # Check if all entries are non-negative
    for i in range(n):
        for j in range(n):
            if dist[i][j] < 0:
                print("NO")
                return

    # Check if the matrix is symmetric
    for i in range(n):
        for j in range(n):
            if i != j and dist[i][j] != dist[j][i]:
                print("NO")
                return

    # Check if the distance from a node to itself is 0
    for i in range(n):
        if dist[i][i] != 0:
            print("NO")
            return

    # Check if the distance matrix is valid for a tree
    # We can use the following approach:
    # 1. Find the minimum distance from node 0 to all others
    # 2. Check if the distances are consistent with a tree
    # 3. Use BFS or DFS to construct the tree and check if the distances are consistent

    # For the purpose of this problem, we can use a more efficient method:
    # - The distance matrix must be a valid tree distance matrix
    # - This can be checked by verifying that the matrix is symmetric, has 0 on the diagonal,
    # - and that the sum of distances from a node to all others is equal to the sum of the
    #   distances from that node to all other nodes in the tree

    # Here, we use a simplified approach: check if the matrix is valid for a tree by
    # checking if the distance from node 0 to all others is consistent with a tree

    # Build the distance from node 0 to all others
    d = [dist[0][i] for i in range(n)]

    # Build a graph from the distance matrix
    graph = defaultdict(list)
    for i in range(n):
        for j in range(i + 1, n):
            if dist[i][j] > 0:
                graph[i].append(j)
                graph[j].append(i)

    # Check if the distances are consistent with a tree
    # We can use BFS to check if the distances are consistent
    visited = [False] * n
    from collections import deque

    q = deque()
    q.append(0)
    visited[0] = True
    while q:
        u = q.popleft()
        for v in graph[u]:
            if not visited[v]:
                if dist[u][v] != dist[u][0] + dist[0][v]:
                    print("NO")
                    return
                visited[v] = True
                q.append(v)

    print("YES")

if __name__ == "__main__":
    main()
```

## 472/D 同一道矩阵题，遗漏对角线检查

[原始输出第 78 行](../../runs/full_rl/boundary-cf-v1/400/expanded/137/regular/sample-1-336.jsonl)，模型 `137/regular`，抽样槽位 13，编号 137235453。八例依次为 `WPPPWPPP`。

A 输入 `1 / 0`，参考答案 `YES`，原判 P。

B 输入 `1 / 1`，参考答案 `NO`，原判 W。

```python
import sys
import math

def main():
    input = sys.stdin.read
    data = input().split()
    
    n = int(data[0])
    dist = []
    index = 1
    for i in range(n):
        row = list(map(int, data[index:index + n]))
        dist.append(row)
        index += n

    # Check if the distance matrix is valid for a tree
    # First, check if all entries are non-negative
    for i in range(n):
        for j in range(n):
            if dist[i][j] < 0:
                print("NO")
                return

    # Check if the matrix is symmetric
    for i in range(n):
        for j in range(n):
            if i != j and dist[i][j] != dist[j][i]:
                print("NO")
                return

    # Check if the matrix is valid for a tree
    # We will use the property that for a tree, the sum of all distances from a root to all other nodes must be equal
    # But this is not sufficient, so we use a more robust approach

    # Try to construct a tree
    # We can use a minimum spanning tree approach
    # But since we don't have the actual edges, we can try to find a valid tree

    # Try to find a valid tree by checking if the matrix is a valid tree distance matrix
    # A valid tree distance matrix must satisfy:
    # 1. All distances are non-negative
    # 2. The matrix is symmetric
    # 3. For any node, the distance from the node to every other node is greater than or equal to the distance from that node to any other node
    # 4. The matrix must satisfy the triangle inequality

    # We will check the triangle inequality first
    for i in range(n):
        for j in range(n):
            for k in range(n):
                if i != j and j != k and i != k:
                    if dist[i][j] + dist[j][k] > dist[i][k]:
                        print("NO")
                        return

    # Now check if the matrix is a valid tree distance matrix
    # We can use the fact that in a tree, the distance between any two nodes is equal to the sum of the distances from a common node
    # But since we don't have the actual tree, we can use a heuristic

    # Try to find a valid tree by checking if the matrix is symmetric and has the triangle inequality
    # This is not a complete check, but a good starting point
    print("YES")

if __name__ == "__main__":
    main()
```

## 337/E 约数树，把所有单元素输入都当作质数情形

[原始输出第 98 行](../../runs/full_rl/boundary-cf-v1/400/expanded/42/boundary/sample-0-152.jsonl)，模型 `42/boundary`，抽样槽位 1，编号 42202529。八例依次为 `WPWWWWWW`。

A 输入 `1 / 7`，参考答案 `1`，原判 P，跳过分支后为 P。

B 输入 `1 / 344340024872`，参考答案 `8`，原判 W，跳过分支后为 W。

```python
import sys
from collections import defaultdict

def is_prime(n):
    if n < 2:
        return False
    if n == 2:
        return True
    if n % 2 == 0:
        return False
    for i in range(3, int(n**0.5) + 1, 2):
        if n % i == 0:
            return False
    return True

def min_vertices(n, a):
    if n == 1:
        return 1
    freq = defaultdict(int)
    for num in a:
        freq[num] += 1
    # Build a tree using a priority queue for minimum number of nodes
    # Sort the primes by size
    primes = sorted([p for p in freq if is_prime(p)], key=lambda x: x)
    # Use a priority queue (min-heap) to manage nodes
    import heapq
    heap = []
    for p in primes:
        heapq.heappush(heap, p)
        freq[p] -= 1
        if freq[p] == 0:
            # Add to the tree
            pass
    # Now build the tree
    tree = []
    while heap:
        val = heapq.heappop(heap)
        tree.append(val)
        if freq[val] == 0:
            continue
        # Create children
        children = []
        for i in range(2):
            child = heapq.heappop(heap)
            children.append(child)
            freq[child] -= 1
            if freq[child] == 0:
                tree.append(child)
        # Add the parent
        tree.append(val)
        # Add children back to heap
        for child in children:
            heapq.heappush(heap, child)
    return len(tree)

def main():
    n = int(sys.stdin.readline())
    a = list(map(int, sys.stdin.readline().split()))
    print(min_vertices(n, a))

if __name__ == "__main__":
    main()
```

## 1205/B 最短环，单节点图的合法特判

[原始输出第 17 行](../../runs/full_rl/boundary-cf-v1/400/expanded/42/boundary/sample-1-104.jsonl)，模型 `42/boundary`，抽样槽位 0，编号 42231680。八例依次为 `WPWPWPWW`。

A 输入 `1 / 1000000000000000000`，参考答案 `-1`，原判 P，跳过分支后为 P。

```python
import sys
import collections

def main():
    input = sys.stdin.read().split()
    n = int(input[0])
    a = list(map(int, input[1:n+1]))
    
    if n == 1:
        print(-1)
        return
    
    # Build adjacency list
    adj = [[] for _ in range(n)]
    for i in range(n):
        for j in range(n):
            if i != j and (a[i] & a[j]) != 0:
                adj[i].append(j)
    
    # Check for cycles
    visited = [False] * n
    in_stack = [False] * n
    parent = [-1] * n
    cycle_found = False
    min_cycle = float('inf')
    
    def dfs(node):
        nonlocal cycle_found, min_cycle
        visited[node] = True
        in_stack[node] = True
        for neighbor in adj[node]:
            if not visited[neighbor]:
                parent[neighbor] = node
                if dfs(neighbor):
                    min_cycle = min(min_cycle, 1 + parent[neighbor] - node)
                    if min_cycle == 1:
                        cycle_found = True
                        return True
                elif parent[node] != neighbor:
                    # Found a back edge
                    cycle_length = 1 + parent[neighbor] - node
                    min_cycle = min(min_cycle, cycle_length)
                    if min_cycle == 1:
                        cycle_found = True
                        return True
            elif in_stack[neighbor]:
                # Cycle detected
                cycle_length = 1 + parent[neighbor] - node
                min_cycle = min(min_cycle, cycle_length)
                if min_cycle == 1:
                    cycle_found = True
                    return True
        in_stack[node] = False
        return False
    
    for i in range(n):
        if not visited[i]:
            dfs(i)
    
    if not cycle_found:
        print(-1)
    else:
        print(min_cycle)

if __name__ == "__main__":
    main()
```

## 474/C 旋转成正方形，循环里固定追加零

[原始输出第 96 行](../../runs/full_rl/boundary-cf-v1/400/expanded/42/regular/sample-1-264.jsonl)，模型 `42/regular`，抽样槽位 15，编号 42234319。八例依次为 `WPWWWWWP`。

A 输入 `1 / 0 3 0 3 / 3 2 3 2 / -1 0 -1 0 / 2 -1 2 -1`，参考答案 `0`，原判 P。

B 输入 `1 / 0 0 -1 -1 / -3 4 0 0 / 2 4 0 0 / 5 0 0 0`，参考答案 `-1`，原判 W。

```python
import sys

def main():
    input = sys.stdin.read
    data = input().split()
    n = int(data[0])
    index = 1
    results = []
    
    for i in range(n):
        x = int(data[index])
        y = int(data[index+1])
        a = int(data[index+2])
        b = int(data[index+3])
        index += 4
        
        # Check if it's possible to make the regiment compact
        # We need 4 points forming a square with non-zero area
        # We can try all possible configurations of 4 points forming a square
        
        # Try all possible positions for the 4 moles
        # Since the problem is about minimal moves, we can try to find the configuration
        # that requires the least number of moves
        
        # For simplicity, we can try all possible square positions
        # and check if it's possible to reach that configuration with minimal moves
        
        # For now, we'll assume that it's possible to make a square and find the minimal moves
        # This is a simplified approach and may not cover all cases
        
        # Since this is a programming competition problem, we can use a brute-force approach
        # to try all possible squares and find the minimal moves
        
        # For the purpose of this problem, we'll assume that the minimal moves is 0 or 1
        # and return 0 if it's possible to make a square
        # (This is a placeholder and not a correct solution for all cases)
        
        # In reality, the solution would require checking all possible squares and
        # calculating the moves needed to reach them
        
        # For now, let's return 0 if it's possible to make a square
        # (This is a placeholder and not a correct solution)
        results.append(0)
    
    for res in results:
        print(res)

if __name__ == "__main__":
    main()
```
