"""Budgeted choice using only the first test and previous random disclosures."""

from collections import defaultdict
from functools import lru_cache
from math import sqrt

# A bit denotes a passing program. A separate 3-bit mask encodes extra tests.
SUBSETS = range(1, 8)


def advantage(mask):
    y = [(mask >> i) & 1 for i in range(4)]
    mean = sum(y) / 4
    sd = sqrt(sum((v - mean) ** 2 for v in y) / 3)
    return tuple((v - mean) / (sd + 1e-6) for v in y)


A = [advantage(mask) for mask in range(16)]


@lru_cache(None)
def gain(before, after, target):
    """Return reduction in normalized squared error and change in projection."""
    assert before & after == after and after & target == target
    b, a, t = A[before], A[after], A[target]
    alignment = sum((x - y) * z for x, y, z in zip(a, b, t)) / 3
    energy = sum(x * x - y * y for x, y in zip(a, b)) / 3
    return 2 * alignment - energy, alignment


def check(w, subset, tests):
    for j in range(3):
        if subset & (1 << j):
            w &= tests[j]
    return w


class History:
    """Counts for a logged random group, one observation per action per group."""

    def __init__(self):
        self.bins = defaultdict(lambda: [0, 0.0, 0.0, 0.0])

    def record(self, m, distinct, outcomes):
        """Pass only randomized calibration labels. The first column is the objective."""
        assert set(outcomes) == set(SUBSETS)
        for s, values in outcomes.items():
            for d in (None, distinct):
                stats = self.bins[m, d, s]
                stats[0] += 1
                for i, val in enumerate(values, 1):
                    stats[i] += val

    def observe(self, w, distinct, tests):
        # Only intersections with first-test winners are required.
        m = w.bit_count()
        outcomes = {}
        target = check(w, 7, tests)
        for s in SUBSETS:
            a = check(w, s, tests)
            loss, proj = gain(w, a, target)
            outcomes[s] = (loss, proj, m - a.bit_count())
        self.record(m, distinct, outcomes)

    def predict(self, m, d, s):
        pool = self.bins[m, None, s]
        specific = self.bins[m, d, s]
        # Five pseudo-observations from the broader pass-count mean.
        return tuple(
            (specific[k] + 5 * pool[k] / max(1, pool[0])) / (specific[0] + 5)
            for k in (1, 2, 3)
        )


def allocate(options, budget):
    """At most one subset per group. Pay for all first-test winners in parallel."""
    states = {0: (0.0, ())}
    for group in options:
        new = {}
        for used, (value, path) in states.items():
            for mask, cost, v in [(0, 0, 0.0)] + group:
                total = used + cost
                if total > budget:
                    continue
                if total not in new or value + v > new[total][0]:
                    new[total] = value + v, path + (mask,)
        states = new
    best = max(states, key=lambda cost: (states[cost][0], -cost))
    return states[best][1]


def choose(visible, history, budget, metric=0, single=False):
    """visible contains only (pass count, number of distinct passing texts)."""
    options = []
    for m, d in visible:
        choices = []
        if m:
            for s in (1, 2, 4) if single else SUBSETS:
                choices.append((s, m * s.bit_count(), history.predict(m, d, s)[metric]))
        options.append(choices)
    return allocate(options, budget)
