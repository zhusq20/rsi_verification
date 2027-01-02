"""Build two displays per teacher solution, with no audit labels in the loss."""

import csv
import hashlib
import math
import os
from pathlib import Path

import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent


def targets(records):
    # Training-side gate only. The cohort itself was selected retrospectively.
    for r in records:
        if all(
            r[name + str(i)] == "pass" for name in ("pair", "stress") for i in (1, 2)
        ):
            yield r["id"], r["sha256"]


def encoded(tokenizer):
    from freeze import original, present
    from rollout import prompt

    pool, _ = original()
    assert tokenizer.eos_token_id == 151645
    with (HERE / "checks.csv").open(newline="") as f:
        for k, expected in targets(csv.DictReader(f)):
            code = (HERE / "candidates" / (k + ".py")).read_bytes()
            assert hashlib.sha256(code).hexdigest() == expected
            text = "```" + "python\n" + code.decode().strip() + "\n" + "```"
            tail = tokenizer.encode(text, add_special_tokens=False) + [
                tokenizer.eos_token_id
            ]
            prefixes = tuple(prompt(tokenizer, present(pool[k], j, j)) for j in (0, 1))
            assert (
                prefixes[0] != prefixes[1]
                and max(map(len, prefixes)) + len(tail) <= 4096
            )
            yield k, prefixes, tail


def pool_loss(nll, temperature=1.0):
    """temperature=None gives the equal-weight two-display control."""
    if nll.shape != (2,):
        raise ValueError("Expected one loss for each display")
    if temperature is None:
        return nll.mean()
    if temperature <= 0 or not math.isfinite(temperature):
        raise ValueError("Use a finite positive temperature")
    return temperature * (torch.logsumexp(nll / temperature, dim=0) - math.log(2))


def repair_loss(model, prefixes, tail, temperature=1.0):
    """One task. Add to the GRPO loss before clipping and the optimizer step."""
    from objective import logits_and_target

    values = []
    for prefix in prefixes:
        logits, labels = logits_and_target(model, prefix, tail)
        values.append(F.cross_entropy(logits.float(), labels))
    return pool_loss(torch.stack(values), temperature)


if __name__ == "__main__":
    from rollout import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(os.environ["MODEL"])
    data = list(encoded(tok))
    with (HERE / "pairs.csv").open("w", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["id", "prompt0_tokens", "prompt1_tokens", "target_tokens"])
        for k, prefixes, tail in data:
            writer.writerow([k, *map(len, prefixes), len(tail)])
