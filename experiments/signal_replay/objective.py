"""Accumulate the on-policy and historical gradients separately, then take one AdamW step."""

import torch
import torch.nn.functional as F


def logits_and_target(model, prompt, tail):
    """Shift by one, with no loss on the prompt and no truncation of the answer."""
    assert prompt and tail and len(prompt) + len(tail) <= 4096
    ids = torch.tensor([prompt + tail], device=next(model.parameters()).device)
    logits = model(
        input_ids=ids[:, :-1], use_cache=False, logits_to_keep=len(tail)
    ).logits[0]
    return logits, ids[0, -len(tail) :]


def update(model, inputs, rows, replay, master, opt, policy_loss, weight):
    """Single replica. Each replay item is a (prompt token IDs, answer token IDs) pair."""
    active = [r for r in rows if r["adv"]]
    params = list(model.parameters())
    opt.zero_grad(set_to_none=True)
    model.zero_grad(set_to_none=True)
    if not active and not replay:
        return dict(active=0, norm=0.0, updated=False, replay_nll=[])
    assert len(inputs) == len({r["id"] for r in rows})
    for r in active:
        logits, targets = logits_and_target(model, inputs[r["id"]], r["tokens"])
        loss = policy_loss(logits, targets, r["adv"]) / (r["size"] * len(inputs))
        loss.backward()
        del loss, logits
    nll = []
    for prefix, tail in replay:
        logits, targets = logits_and_target(model, prefix, tail)
        # Old samples are never given a pseudo-advantage or a policy ratio.
        loss = F.cross_entropy(logits.float(), targets, reduction="mean")
        nll.append(loss.detach().item())
        (loss * (weight / len(replay))).backward()
        del loss, logits
    for p, fp in zip(params, master, strict=True):
        assert p.grad is not None
        fp.grad = p.grad.float()
        p.grad = None
    norm = torch.nn.utils.clip_grad_norm_(master, 1.0, error_if_nonfinite=True)
    before = master[0].detach().clone()
    opt.step()
    opt.zero_grad(set_to_none=True)
    delta = (before - master[0]).norm().item()
    with torch.no_grad():
        torch._foreach_copy_(params, master)
        assert torch.isfinite(torch.stack([p.norm() for p in master])).all()
    assert delta > 0.0
    return dict(
        active=len(active),
        norm=norm.item(),
        updated=True,
        embedding_delta=delta,
        replay_nll=nll,
    )
