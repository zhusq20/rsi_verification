"""Reference math for a weak reward interface. No live reward logs are used."""

from math import sqrt, erf
import numpy as np


def directions(pair_gradients, rank):
    """Compute the basis BEFORE scoring, from pairwise log-policy gradients."""
    g = np.asarray(pair_gradients, float)
    assert g.ndim == 2 and 1 <= rank <= min(g.shape)
    g = g / np.maximum(np.linalg.norm(g, axis=1, keepdims=True), 1e-12)
    basis = np.linalg.svd(g, full_matrices=False)[2][:rank]
    return basis, g @ basis.T


def limit(coords, spent, budget, sigma):
    """Per-test squared influence accounting. One unique test ID per row."""
    coords = np.asarray(coords, float)
    spent = np.asarray(spent, float)
    assert spent.shape == (len(coords),) and sigma > 0
    assert np.all(spent >= 0) and np.all(spent <= budget + 1e-12)
    cost = np.sum(coords**2, axis=1) / sigma**2
    scale = np.minimum(
        1, np.sqrt(np.maximum(0, budget - spent) / np.maximum(cost, 1e-30))
    )
    limited = coords * scale[:, None]
    return limited, spent + np.sum(limited**2, axis=1) / sigma**2


def release(coords, reward_diffs, sigma, rng):
    """One pair per task. Only the returned vector is revealed. Toy RNG."""
    h = np.asarray(coords, float)
    d = np.asarray(reward_diffs, float)
    assert d.shape == (len(h),) and np.isin(d, [-1, 0, 1]).all()
    assert np.max(np.linalg.norm(h, axis=1)) <= 1 + 1e-10 and sigma > 0
    return (d @ h + rng.normal(size=h.shape[1]) * sigma) / len(h)


def bound(rounds, sigma, clip=1.0):
    # Replacing one hidden test changes the sum by at most 2 * clip.
    return min(1, sqrt(rounds) * clip / sigma)


def binary_accuracy(signal, sigma, copies):
    """Sign of the mean of copies independent Gaussian observations."""
    return 0.5 * (1 + erf(signal * sqrt(copies) / (sigma * sqrt(2))))


if __name__ == "__main__":
    # Constructed example: 64 aligned unit directions and one private direction.
    g = np.zeros((65, 2))
    g[:64, 0], g[64, 1] = 1, 1
    b, h = directions(g, 1)
    assert np.linalg.norm(h[64]) < 1e-9
    assert np.allclose((np.ones(len(h)) @ h) @ b, [64.0, 0.0])
    b, h = directions(g, 2)
    rng = np.random.default_rng(7)
    d = np.ones(len(g))
    assert release(h, d, 8, rng).shape == (2,)
    balance = np.zeros(len(g))
    for _ in range(50):
        limited, balance = limit(h, balance, 0.04, 8)
    assert np.max(balance) <= 0.04 + 1e-12 and np.allclose(limited, 0)
    # Copying a released statistic consumes no additional budget.
    # Changing the candidates or contrast requires a new release.
    for k in [1, 50]:
        print(
            "independent releases",
            k,
            "generic bound",
            bound(k, 8),
            "sign recovery at signals 1 and 64",
            [round(binary_accuracy(s, 8, k), 5) for s in [1, 64]],
        )
    # No advantage if the wrong shortcut itself has a large shared component.
    d[:64] = -1
    assert np.allclose((d @ h) @ b, [-64.0, 1.0])
