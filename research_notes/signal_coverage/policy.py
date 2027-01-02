"""Screen two answers, then seek the missing side of a verified comparison."""


def screen(query, order, tests, priority, *, alternate=True, prioritize=True):
    """Four positional arguments as in hidden_pairs.policy.confirm, fixed depth 4.

    query(g, a, j) exposes one Boolean. Each group has a common random suite
    of four tests. Only the order of checking that suite depends on the slot.
    """
    n = len(order)
    budget = 4 * n
    live = [[] for _ in order]
    failed = [[] for _ in order]
    pairs = [None] * n

    def ask(g, a, j):
        nonlocal budget
        assert budget > 0
        budget -= 1
        ok = query(g, a, j)
        if type(ok) is not bool:
            raise TypeError("expected a Boolean test result")
        if not ok:
            failed[g].append(a)
        return ok

    def probe(g, slot):
        a = order[g][slot]
        j = tests[g][int(alternate and slot >= 2)]
        if ask(g, a, j):
            live[g].append((a, j))

    def finish(g):
        if not failed[g]:
            return
        while budget and live[g]:
            a, checked = live[g].pop()
            for j in tests[g][:4]:
                if j == checked:
                    continue
                if not budget or not ask(g, a, j):
                    break
            else:
                pairs[g] = (a, failed[g][0])
                return

    for g in range(n):
        assert len(set(tests[g][:4])) == 4 and sorted(order[g]) == list(range(4))
        probe(g, 0)
        probe(g, 1)
    for g in priority:
        finish(g)
    for slot in (2, 3):
        remaining = [g for g in priority if pairs[g] is None]
        if prioritize:
            # After finish, an unresolved group with live candidates has no failure.
            remaining.sort(key=lambda g: not live[g])
        for g in remaining:
            if not budget:
                break
            probe(g, slot)
            finish(g)
    return pairs, 4 * n - budget
