"""Reference calculation on flat FP32/FP64 vectors, for small-scale checks only.

The optimizer state and losses are inputs. This never calls the trainer. Gradients
follow the descent convention and the probe score is to be maximized.
"""

import torch
from value import A, check, SUBSETS


def next_weights(theta, grad, m, v, step, lr=1e-6):
    """One continuous global-norm-clipped AdamW step (no decay), step starts at 1."""
    if step < 1:
        raise ValueError("Expected the next effective optimizer step.")
    grad = grad * (1 / (torch.linalg.vector_norm(grad) + 1e-6)).clamp(max=1)
    first = (0.9 * m + 0.1 * grad) / (1 - 0.9**step)
    second = (0.999 * v + 0.001 * grad.square()) / (1 - 0.999**step)
    # At a zero second moment, both old v and this coordinate of grad are zero.
    # Use the directional derivative at this point for a valid zero first moment.
    pos = second > 0
    root = torch.where(pos, torch.where(pos, second, 1.0).sqrt(), 0.0)
    return theta - lr * first / (root + 1e-8)


def prices(theta, grad, m, v, step, probe, row_grads, lr=1e-6):
    """d probe(next weights) / d advantage_i. Requires an active reference batch.

    grad is the entire pre-clip batch gradient. row_grads yields FOUR gradients
    of individual mean token NLLs before scaling by advantage or batch size.
    The probe callable takes flat weights and returns a scalar torch tensor.
    """
    with torch.enable_grad():
        g = grad.detach().requires_grad_(True)
        params = next_weights(theta.detach(), g, m.detach(), v.detach(), step, lr)
        (shadow,) = torch.autograd.grad(probe(params), g)
    dots = [torch.dot(row.detach(), shadow).item() / 48 for row in row_grads]
    if len(dots) != 4:
        raise ValueError("Supply all four rows, including zero-advantage ones.")
    return dots


def labels(w, tests, prices):
    """One linearized change per subset on a randomly disclosed group."""
    out = {}
    for s in SUBSETS:
        a = check(w, s, tests)
        out[s] = sum(p * (y - x) for p, x, y in zip(prices, A[w], A[a], strict=True))
    return out
