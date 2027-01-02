"""Coverage8: seek the first mixed group, then reuse the budget for current answers."""

from dataclasses import dataclass
from math import sqrt

from research_notes.verified_group.policy import centered, decide


@dataclass(frozen=True)
class History:
    positives: int = 0
    calls: int = 0  # only since the first successful update
    visits: int = 0
    hits: int = 0
    passed_last: bool = True

    @property
    def score(self):
        return (self.positives + 1) / (self.calls + 8) / sqrt(1 + self.hits)


def select(ids, order, tests, priority, ask, past, *, method="coverage8"):
    """No future information. Only the eight paid Boolean queries may enter state.

    Returns a pure history delta. Commit only after the step completes. Reconstruct
    by replaying paid queries in order on restart, not by reading audit files.
    """
    n = len(ids)
    if not (
        n == len(set(ids)) == len(tests) == len(order)
        and sorted(priority) == list(range(n))
        and all(sorted(x) == list(range(4)) for x in order)
        and all(sorted(x) == list(range(8)) for x in tests)
    ):
        raise ValueError("Expected distinct questions and complete permutations")
    h = [past.get(q, History()) for q in ids]
    if method in ("group8", "priority"):
        # Minimal control: keep all Group8 stages; change only the tie-breaker.
        if method == "priority":
            priority = sorted(priority, key=lambda g: bool(h[g].hits))
        weights, trace = decide("group8", ask, order, tests, priority)
        return (
            weights,
            trace,
            {
                q: History(hits=h[g].hits + int(any(weights[g])))
                for g, q in enumerate(ids)
            },
        )
    if method not in ("coverage8", "uniform", "all_slots", "second_test", "extra4"):
        raise ValueError(method)

    labels = [[None] * 4 for _ in ids]
    depth = [[0] * 4 for _ in ids]
    trace = []
    budget = 4 * n
    cold = [g for g in priority if not h[g].hits]
    covered = [g for g in priority if h[g].hits]

    def test(g, a):
        k = depth[g][a]
        assert labels[g][a] is None and k < 8 and len(trace) < budget
        j = tests[g][k]
        v = ask(g, a, j)
        if type(v) is not bool:
            raise TypeError("Test result must be Boolean")
        depth[g][a] += 1
        trace.append((g, a, j, v))
        if not v:
            labels[g][a] = False
        elif k == 7:
            labels[g][a] = True

    def finish(g, first_only):
        if False not in labels[g]:
            return
        for a in order[g]:
            if first_only and True in labels[g]:
                return
            while len(trace) < budget and depth[g][a] and labels[g][a] is None:
                test(g, a)

    # Discovery. No positive without all eight passes, no update without a loser.
    for g in cold:
        for a in order[g][:2]:
            test(g, a)
    for g in cold:
        finish(g, True)
    for j in (2, 3):
        for g in cold:
            if len(trace) == budget:
                break
            if True in labels[g]:
                continue
            if h[g].passed_last or False not in labels[g] or method == "all_slots":
                test(g, order[g][j])
                finish(g, True)
        # Post-hoc midpoint: at most four extra probes, to avoid abandoning
        # a previously unsuccessful question after the same two slots.
        if method == "extra4" and j == 2:
            extra = 0
            for g in cold:
                if len(trace) == budget or extra == 4:
                    break
                a = order[g][2]
                if True not in labels[g] and not depth[g][a]:
                    test(g, a)
                    extra += 1
                    finish(g, True)

    if method == "second_test":
        for g in cold:
            if h[g].visits % 8 or False in labels[g]:
                continue
            for a in order[g]:
                if len(trace) == budget:
                    break
                test(g, a)
                if False in labels[g]:
                    finish(g, True)
                    break

    # Consolidation. Prefer already useful groups; then backfill any spare slots.
    if method != "uniform":
        covered.sort(key=lambda g: -h[g].score)

    def expand(g):
        for a in order[g]:
            if len(trace) < budget and depth[g][a] == 0:
                test(g, a)
        finish(g, False)

    for g in cold:
        if True in labels[g]:
            expand(g)
    for g in covered:
        expand(g)
    for g in priority:
        if len(trace) == budget:
            break
        expand(g)

    weights = [centered(row) for row in labels]
    nxt = {}
    for g, q in enumerate(ids):
        hits = h[g].hits + int(any(weights[g]))
        first_pass = any(
            k > 1 or (k == 1 and labels[g][a] is None) for a, k in enumerate(depth[g])
        )
        nxt[q] = History(
            h[g].positives + sum(w > 0 for w in weights[g]),
            h[g].calls + sum(depth[g]) if hits else 0,
            h[g].visits + 1,
            hits,
            first_pass,
        )
    return weights, trace, nxt
