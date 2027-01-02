"""Budgeted certification and group-centered weights. No access to audit or text."""

from math import sqrt

from research_notes.hidden_pairs.policy import confirm, sequential
from research_notes.signal_coverage.policy import screen


def centered(labels, *, standardize=False):
    """Project 2*(binary reward - group mean) onto known, zero-sum coordinates."""
    n = sum(x is not None for x in labels)
    p = sum(x is True for x in labels)
    if p == 0 or p == n:
        return [0.0] * len(labels)
    scale = 2.0
    if standardize:
        scale = 1 / (sqrt(p * (n - p) / (n * (n - 1))) + 1e-6)
    return [0.0 if x is None else scale * (x - p / n) for x in labels]


def expand(ask, order, tests, priority, depth, remaining):
    """Probe two slots per group. Complete live answers only after a failure."""
    live = [[] for _ in order]
    failed = [False] * len(order)
    won = [False] * len(order)

    def probe(g, slot):
        i = order[g][slot]
        if ask(g, i, tests[g][0]):
            live[g].append(i)
        else:
            failed[g] = True

    def resolve(g):
        while failed[g] and live[g] and remaining():
            i = live[g].pop()
            for j in tests[g][1:depth]:
                if not remaining() or not ask(g, i, j):
                    break
            else:
                won[g] = True

    for g in range(len(order)):
        probe(g, 0)
        probe(g, 1)
    for g in priority:
        resolve(g)
    for slot in (2, 3):
        # Stable tie-breaking by the common, pre-drawn random permutation.
        for g in sorted(priority, key=lambda g: (not won[g], not live[g])):
            if not remaining():
                return
            probe(g, slot)
            resolve(g)


def decide(arm, query, order, tests, priority):
    """Return per-group weights and (group, slot, zero-based test, result) trace.

    query(g, i, j) must return a Boolean. One paid query per attempted test,
    including invalid programs. No lookahead beyond the 4 * len(order) cap.
    """
    n = len(order)
    if (
        not n
        or sorted(priority) != list(range(n))
        or len(tests) != n
        or any(sorted(o) != list(range(4)) for o in order)
        or any(sorted(t) != list(range(8)) for t in tests)
    ):
        raise ValueError("Expected permutations of groups, four slots and eight tests")
    depth = {
        "rotate": 1,
        "seq2": 2,
        "confirm4": 4,
        "reuse4": 4,
        "screen4": 4,
        "lazy4": 4,
        "lazy8": 8,
        "reuse8": 8,
        "pair8": 8,
        "std8": 8,
        "pair4": 4,
        "group4": 4,
        "group6": 6,
        "group8": 8,
        "confirm8": 8,
    }[arm]
    trail = []
    seen = set()
    labels = [[None] * 4 for _ in order]
    passed = [[0] * 4 for _ in order]

    def remaining():
        return 4 * n - len(trail)

    def ask(g, a, j):
        if (
            not remaining()
            or j not in tests[g][:depth]
            or (g, a, j) in seen
            or labels[g][a] is not None
        ):
            raise ValueError("Invalid, redundant or over-budget query")
        seen.add((g, a, j))
        ok = query(g, a, j)
        if type(ok) is not bool:
            raise TypeError("Expected a Boolean")
        trail.append((g, a, j, ok))
        if not ok:
            labels[g][a] = False
        else:
            passed[g][a] += 1
            if passed[g][a] == depth:
                labels[g][a] = True
        return ok

    pairs = None
    if arm == "rotate":
        for g in range(n):
            for a in range(4):
                ask(g, a, tests[g][0])
    elif arm.startswith("lazy"):
        for g in priority:
            for a in order[g]:
                for j in tests[g][:depth]:
                    if not remaining() or not ask(g, a, j):
                        break
    elif arm == "seq2":
        pairs, _ = sequential(ask, order, tests, priority, depth)
    elif arm.startswith("confirm") or arm.startswith("reuse"):
        chosen, _ = confirm(ask, order, tests, priority, depth)
        if not arm.startswith("reuse"):
            pairs = chosen
    elif arm == "screen4":
        pairs, _ = screen(ask, order, tests, priority)
    else:
        expand(ask, order, tests, priority, depth, remaining)
        if arm.startswith("pair"):
            pairs = [
                (
                    next(i for i in o if row[i] is True),
                    next(i for i in o if row[i] is False),
                )
                if True in row and False in row
                else None
                for row, o in zip(labels, order, strict=True)
            ]
    if pairs is not None:
        weights = [[0.0] * 4 for _ in order]
        for g, pair in enumerate(pairs):
            if pair is not None:
                a, b = pair
                assert labels[g][a] is True and labels[g][b] is False
                weights[g][a], weights[g][b] = 1.0, -1.0
    else:
        weights = [
            centered(row, standardize=arm in ("rotate", "std8")) for row in labels
        ]
    return weights, trail
