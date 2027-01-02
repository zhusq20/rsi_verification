"""Binary verifier callbacks. No exposure of the test content to the generator."""


def select(query, order, tests, priority, mode="ties"):
    """Return verified (better, worse) indices or None per group, and logical cost.

    order[g] is a permutation of four answer indices, tests[g] an ordered
    pair of distinct check IDs. priority is a random permutation of groups.
    Only query(g, answer, test) -> bool reveals a test result.
    """
    n = len(order)
    remaining = 4 * n
    pairs = [None] * n
    first = [None] * n
    if mode not in ("two", "ties", "pass_first", "random", "full"):
        raise ValueError(mode)

    def check(g, idx):
        nonlocal remaining
        i = order[g][idx]
        if mode != "full" and remaining < 2:
            return
        for j in tests[g]:
            remaining -= 1
            ok = query(g, i, j)
            if type(ok) is not bool:
                raise ValueError("Verifier must return a Boolean")
            if not ok:
                break
        if first[g] is None:
            first[g] = (i, ok)
        else:
            a, passed = first[g]
            if passed != ok and pairs[g] is None:
                pairs[g] = (a, i) if passed else (i, a)

    for g in range(n):
        check(g, 0)
        check(g, 1)
    if mode == "pass_first":
        priority = sorted(priority, key=lambda g: not first[g][1])
    if mode != "two":
        for idx in (2, 3):
            for g in priority:
                if pairs[g] is None or mode in ("random", "full"):
                    check(g, idx)
    return pairs, 4 * n - remaining


def confirm(query, order, tests, priority, depth):
    """Screen three answers, then look for a fully checked winner against a failure.

    Hold back a fourth answer per group. Spend at most 4*n calls in total.
    Scores of incomplete candidates must never reach the optimizer.
    """
    n = len(order)
    budget = 4 * n
    out = [None] * n
    live = [[] for _ in order]
    failed = [[] for _ in order]

    def test(g, a, j):
        nonlocal budget
        assert budget > 0
        budget -= 1
        ok = query(g, a, tests[g][j])
        if type(ok) is not bool:
            raise ValueError("Verifier must return a Boolean")
        if not ok:
            failed[g].append(a)
        return ok

    def probe(g, a):
        if test(g, a, 0):
            live[g].append(a)

    def finish(g):
        if not failed[g] or out[g] is not None:
            return
        while live[g] and budget:
            a = live[g].pop()
            for j in range(1, depth):
                if not budget or not test(g, a, j):
                    break
            else:
                out[g] = (a, failed[g][0])
                return

    for g in range(n):
        if not 2 <= depth <= len(tests[g]):
            raise ValueError("Insufficient independent checks")
        for a in order[g][:3]:
            probe(g, a)
    for g in priority:
        finish(g)
    # Use leftover calls to look for a contrast with the fourth answer.
    for g in priority:
        if not budget:
            break
        if out[g] is None:
            probe(g, order[g][3])
            finish(g)
    return out, 4 * n - budget


def sequential(query, order, tests, priority, depth):
    """Random group order. Stop checking each group as soon as a pair exists."""
    n = len(order)
    budget = 4 * n
    pairs = [None] * n
    for g in priority:
        pos = neg = None
        for a in order[g]:
            for j in tests[g][:depth]:
                if budget == 0:
                    return pairs, 4 * n
                budget -= 1
                ok = query(g, a, j)
                if type(ok) is not bool:
                    raise ValueError("Verifier must return a Boolean")
                if not ok:
                    if neg is None:
                        neg = a
                    break
            else:
                if pos is None:
                    pos = a
            if pos is not None and neg is not None:
                pairs[g] = pos, neg
                break
    return pairs, 4 * n - budget
