"""Exact finite sums for a single full-group GRPO update. Standard library only."""

from argparse import ArgumentParser
from math import exp, fsum, lgamma, log, log1p, sqrt

EPS = 1e-6


def weight(g, m, eps=EPS):
    if m == 0 or m == g:
        return 0.0
    return m * (g - m) / g**2 / (sqrt(m * (g - m) / (g * (g - 1))) + eps)


def mixed(g, r, eps=EPS):
    """Yield count, probability, group coefficient for mixed rewards."""
    if not 0 < r < 1:
        return
    for m in range(1, g):
        logp = (
            lgamma(g + 1)
            - lgamma(m + 1)
            - lgamma(g - m + 1)
            + m * log(r)
            + (g - m) * log1p(-r)
        )
        yield m, exp(logp), weight(g, m, eps)


def moments(g, r, delta, var_pass=0.0, var_fail=0.0, eps=EPS):
    """Mean and variance of a scalar projection of the single-group gradient."""
    first, second = [], []
    for m, prob, w in mixed(g, r, eps):
        first.append(prob * w * delta)
        second.append(prob * w**2 * (delta**2 + var_pass / m + var_fail / (g - m)))
    mu = fsum(first)
    return mu, max(0.0, fsum(second) - mu**2)


def signal(g, k, p, q, eps=EPS):
    """Coefficient of the correct-minus-wrong mean score, homogeneous mistakes."""
    r = p + (1 - p) * q**k
    return moments(g, r, p / r, eps=eps)[0]


def solve(p, q, budget, gen, test, max_tests=None, max_answers=None, eps=EPS):
    """Optimal (coefficient, G, K) for a fixed number of prompts, per-prompt cost."""
    if not (0 < p < 1 and 0 <= q < 1 and gen >= 0 and test > 0 and eps >= 0):
        raise ValueError("Require 0<p<1, 0<=q<1, gen>=0, test>0, eps>=0")
    kmax = (budget // 2 - gen) // test
    if max_tests is not None:
        kmax = min(max_tests, kmax)
    options = []
    for k in range(1, kmax + 1):
        g = budget // (gen + k * test)
        if max_answers is not None:
            g = min(g, max_answers)
        if g >= 2:
            options.append((signal(g, k, p, q, eps), g, k))
    if not options:
        raise ValueError("No feasible group with at least two answers")
    return max(options, key=lambda row: row[0])


def counterexample(a, g, k):
    """Derivative of expected true pass rate at learning rate zero."""
    r = 0.2 + 0.4 * (0.8**k + 0.2**k)
    cov = 0.2 + 0.4 * (-a * 0.8**k + (a - 0.5) * 0.2**k)
    return 0.2 * moments(g, r, cov / (r * (1 - r)))[0]


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--p", type=float, default=0.2)
    parser.add_argument("--q", type=float, default=0.5)
    parser.add_argument("--gen", type=int, default=1)
    parser.add_argument("--test", type=int, default=1)
    parser.add_argument(
        "--budgets", type=int, nargs="+", default=[8, 16, 32, 64, 128, 256]
    )
    parser.add_argument("--max-tests", type=int)
    parser.add_argument("--max-answers", type=int)
    args = parser.parse_args()
    print("b G K signal")
    for b in args.budgets:
        s, g, k = solve(
            args.p, args.q, b, args.gen, args.test, args.max_tests, args.max_answers
        )
        print(b, g, k, f"{s:.8f}")
    print("separate caps: G<=4, G*K<=4, three-action example")
    print("G K derivative(a=.25) derivative(a=.75)")
    for g, k in [(2, 1), (3, 1), (4, 1), (2, 2)]:
        print(g, k, *(f"{counterexample(a, g, k):+.8f}" for a in (0.25, 0.75)))
