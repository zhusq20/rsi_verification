"""RL Tango Eq. 2–9. Use pinned author templates and scoring functions."""

import math
import re
import runpy

import torch
from core import normalize
from paper_sft import AUTHOR

fmt = runpy.run_path(str(AUTHOR / "verl/utils/reward_score/format.py"))
math_score = runpy.run_path(str(AUTHOR / "verl/utils/reward_score/math_verify.py"))[
    "compute_score"
]


def grade(label, solution):
    return bool(math_score(solution, label))


STEP = re.compile(r"<step>(.*?)</step>", re.S)
SECTION = re.compile(r"<step_verification>(.*?)</step_verification>", re.S)
JUDGE = re.compile(
    r"<step>(.*?)\\box(?:ed)?\{(CORRECT|INCORRECT)\}(?:\.?\s*)?</step>", re.I | re.S
)
FINAL = re.compile(
    r"<final_verification>\\box(?:ed)?\{(CORRECT|INCORRECT)\}(?:\.?\s*)?</final_verification>",
    re.I,
)


def score(solution, review, truth):
    k = len(STEP.findall(solution))
    section = SECTION.search(review)
    votes = [
        lab.upper() == "CORRECT"
        for _, lab in JUDGE.findall(section[1] if section else "")
    ]
    match = FINAL.search(review)
    decision = (match[1].upper() == "CORRECT") if match else None
    form = (
        fmt["verifier_format_reward"](
            review, k, fmt["generator_format_reward"](solution)
        )
        if match
        else 0.0
    )
    correct = float(decision is not None and decision == truth)
    return dict(
        decision=decision,
        steps=votes,
        k=k,
        aligned=(len(votes) == k and k > 0),
        format=form,
        correct=correct,
        reward=correct + 0.8 * form,
    )


def reweight(truths, ema):
    n = sum(truths)
    counts = [len(truths) - n, n]
    ema = (
        counts
        if ema is None
        else [0.8 * x + 0.2 * y for x, y in zip(ema, counts, strict=True)]
    )
    raw = [1 / (math.sqrt(v) + 1e-6) for v in ema]
    scale = len(truths) / sum(raw[int(v)] for v in truths)
    return ema, [r * scale for r in raw]


def verifier_adv(votes, records, ema):
    for v, r in zip(votes, records, strict=True):
        v.reward = r["reward"]
    _, z = normalize(None, votes)
    ema, weights = reweight([r["truth"] for r in records], ema)
    return (
        [
            torch.full((s.response_length,), float(a) * weights[int(r["truth"])])
            for s, a, r in zip(votes, z, records, strict=True)
        ],
        ema,
        weights,
    )


def step_locations(tok, s):
    # Decode the actual token pieces. Retokenization could change boundaries.
    ids = s.tokens[-s.response_length :]
    ends = [m.end() for m in STEP.finditer(s.response)]
    if not ends:
        return []
    # Normal case is an exact roundtrip. Use incremental prefix lengths otherwise.
    enc = tok(s.response, add_special_tokens=False, return_offsets_mapping=True)
    if ids[: len(enc.input_ids)] == enc.input_ids:
        return [
            next(i for i, (_, right) in enumerate(enc.offset_mapping) if right >= end)
            for end in ends
        ]
    result = []
    for end in ends:
        lo, hi = 1, len(ids)
        while lo < hi:
            mid = (lo + hi) // 2
            if len(tok.decode(ids[:mid], skip_special_tokens=True)) >= end:
                hi = mid
            else:
                lo = mid + 1
        result.append(lo - 1)
    return result


def solver_adv(tok, answers, records, alpha):
    for s, r in zip(answers, records, strict=True):
        s.reward = float(r["truth"])
    _, outcome = normalize(None, answers)
    signals = {}
    for i, (s, r) in enumerate(zip(answers, records, strict=True)):
        if r["aligned"]:
            for pos, v in zip(step_locations(tok, s), r["steps"], strict=True):
                signals.setdefault(s.group_index, []).append(
                    (i, pos, (1 if v else -1) / r["k"])
                )
    if not signals:
        return [
            torch.full((s.response_length,), float(a)) for a, s in zip(outcome, answers)
        ]
    step = [torch.zeros(s.response_length) for s in answers]
    for entries in signals.values():
        x = torch.tensor([e[2] for e in entries])
        if x.numel() > 1:
            x = (x - x.mean()) / (x.std() + 1e-6)
        for (i, pos, _), z in zip(entries, x):
            step[i][pos] += z
    return [
        (1 - alpha) * float(a) + alpha * x.flip(0).cumsum(0).flip(0)
        for a, x in zip(outcome, step)
    ]
