"""Pick the candidates the label-review panel judges: the flagged ones and a control sample."""
from __future__ import annotations

import hashlib
from collections import defaultdict

VERDICTS = ("PASS", "FAIL")


def _hash_key(seed: int, candidate_id: str) -> str:
    return hashlib.sha256(f"{seed}:{candidate_id}".encode("utf-8")).hexdigest()


def _allot(sizes: dict[str, int], cap: int) -> dict[str, int]:
    """Split `cap` across the keys of `sizes` in proportion to them, by largest remainder.

    Exact integer arithmetic; remainder ties go to the smaller key. Needs cap < sum(sizes).
    """
    total = sum(sizes.values())
    quota = {k: cap * n // total for k, n in sizes.items()}
    left = cap - sum(quota.values())
    by_remainder = sorted(sizes, key=lambda k: (-(cap * sizes[k] % total), k))
    for k in by_remainder[:left]:
        quota[k] += 1
    return quota


def select_items(decisions: list[dict], labels: dict[str, tuple[str, str]], verifiers: list[dict],
                 split_task_ids: set[str], cap: int = 150, n_controls: int = 30,
                 seed: int = 20261206, with_unreviewed: bool = False) -> list[dict]:
    """The review items: {candidate_id, task_id, kind, klass, n_usable, n_disagree, sampled}.

    `labels` maps candidate_id to (label, klass). Only candidates of `split_task_ids` count. A usable
    verdict is PASS or FAIL from a delivered verifier. Flagged: n_usable >= 1 and at least 2/3 of the
    usable verdicts disagree with the label (3 * n_disagree >= 2 * n_usable). More than `cap` flagged
    candidates are sampled: cap is allotted across klass by largest remainder, and within a klass
    candidates are ordered by sha256(f"{seed}:{candidate_id}"). Controls are the first `n_controls`
    unflagged candidates with a usable verdict in the same hash order. `sampled` is True on every
    flagged item when the cap forced sampling. With `with_unreviewed`, the flagged candidates the cap
    left out follow as items of kind "unreviewed" (never sent to the panel; the worst-case exclusion
    needs them).
    """
    delivered = {v["verifier_id"] for v in verifiers if v["delivered"]}
    tally: dict[str, list[int]] = {}  # candidate_id -> [n_usable, n_disagree]
    task_of: dict[str, str] = {}
    for d in decisions:
        cid = d["candidate_id"]
        if (d["task_id"] not in split_task_ids or d["verifier_id"] not in delivered
                or d["verdict"] not in VERDICTS or cid not in labels):
            continue
        t = tally.setdefault(cid, [0, 0])
        t[0] += 1
        t[1] += d["verdict"] != labels[cid][0]
        task_of[cid] = d["task_id"]

    def item(cid: str, kind: str, sampled: bool) -> dict:
        return {"candidate_id": cid, "task_id": task_of[cid], "kind": kind, "klass": labels[cid][1],
                "n_usable": tally[cid][0], "n_disagree": tally[cid][1], "sampled": sampled}

    flagged = [c for c, (n, k) in tally.items() if 3 * k >= 2 * n]
    unflagged = sorted((c for c in tally if c not in set(flagged)), key=lambda c: _hash_key(seed, c))
    sampled = len(flagged) > cap
    unreviewed: list[str] = []
    if sampled:
        by_klass: dict[str, list[str]] = defaultdict(list)
        for c in flagged:
            by_klass[labels[c][1]].append(c)
        quota = _allot({k: len(v) for k, v in by_klass.items()}, cap)
        ordered = {k: sorted(by_klass[k], key=lambda c: _hash_key(seed, c)) for k in sorted(by_klass)}
        flagged = [c for k, cs in ordered.items() for c in cs[:quota[k]]]
        unreviewed = [c for k, cs in ordered.items() for c in cs[quota[k]:]]
    else:
        flagged.sort(key=lambda c: (labels[c][1], _hash_key(seed, c)))
    return ([item(c, "flagged", sampled) for c in flagged]
            + [item(c, "control", False) for c in unflagged[:n_controls]]
            + [item(c, "unreviewed", True) for c in unreviewed if with_unreviewed])
