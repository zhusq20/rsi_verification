"""Training-only operations. No evaluation data, source heuristics or GPU dependencies."""

from __future__ import annotations

import hashlib
import json
import random
from collections import Counter
from itertools import groupby
from pathlib import Path

ARMS = ("S", "R", "T")
QUOTA = 2
FIRST, LAST = 301, 400
BATCH, DRAWS = 32, 4
BOTH = ["pass", "pass"]
STOPS = (151645, 151643)
STATUSES = {"pass", "wrong", "runtime", "timeout", "invalid"}


def key(row):
    return row["id"], row["show"]


def sha(path):
    with Path(path).open("rb") as f:
        return (
            hashlib.file_digest(f, "sha256").hexdigest()
            if hasattr(hashlib, "file_digest")
            else stream_hash(f)
        )


def stream_hash(f):
    h = hashlib.sha256()
    for block in iter(lambda: f.read(4 << 20), b""):
        h.update(block)
    return h.hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def records(path):
    with path.open() as f:
        return list(map(json.loads, f))


def save_text(path, content, *, freeze=False):
    path.parent.mkdir(exist_ok=True, parents=True)
    if freeze and path.exists():
        if path.read_text() != content:
            raise ValueError(f"frozen artifact does not match {path}")
        return
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(content)
    temp.replace(path)


def save(path, value, *, freeze=False):
    save_text(
        path,
        json.dumps(value, sort_keys=True, ensure_ascii=False, indent=2, allow_nan=False)
        + "\n",
        freeze=freeze,
    )


def jsonl(path, rows, *, freeze=True):
    save_text(
        path,
        "".join(
            json.dumps(r, sort_keys=True, ensure_ascii=False, allow_nan=False) + "\n"
            for r in rows
        ),
        freeze=freeze,
    )


def validate(rows, scheduled, seed, step):
    """Check order, prompt version, response/case completeness and sampling stream."""
    assert len(rows) == BATCH * DRAWS and len(scheduled) == BATCH
    assert len({q["id"] for q in scheduled}) == BATCH
    for i, r in enumerate(rows):
        q = scheduled[i // DRAWS]
        assert key(r) == key(q) and q["show"] in (0, 1)
        assert (
            r["slot"] == i % DRAWS
            and r["seed"] == seed * 1_000_000 + step * len(rows) + i
        )
        assert len(r["tests"]) == 2 and set(r["tests"]) <= STATUSES
        assert ("invalid" not in r["tests"]) or r["tests"] == ["invalid"] * 2
        assert 0 < len(r["tokens"]) <= 2048
        assert r["stopped"] == (r["tokens"][-1] in STOPS)
        assert not set(r["tokens"][:-1]).intersection(STOPS)
        if not r["stopped"]:
            assert len(r["tokens"]) == 2048 and r["tests"] == ["invalid"] * 2


def history(batches):
    """For each exact prompt, freeze the earliest joint pass (step then slot)."""
    bank = {}
    previous = 200
    for step, rows in batches:
        if step != previous + 1 or step >= FIRST:
            raise ValueError("history must be a contiguous prefix of steps 201–300")
        previous = step
        for r in rows:
            if r["tests"] != BOTH or key(r) in bank:
                continue
            assert r["stopped"] and r["valid"] and r["tokens"][-1] in STOPS
            bank[key(r)] = dict(
                step=step,
                **{
                    k: r[k]
                    for k in (
                        "id",
                        "show",
                        "slot",
                        "seed",
                        "tokens",
                        "response",
                        "stopped",
                        "tests",
                    )
                },
            )
    if previous != FIRST - 1:
        raise ValueError("incomplete history")
    return dict(sorted(bank.items()))


def groups(rows):
    seen = set()
    for k, g in groupby(rows, key=key):
        group = list(g)
        assert k[0] not in seen and [r["slot"] for r in group] == list(range(DRAWS))
        seen.add(k[0])
        yield k, group


def opportunities(rows):
    """Shown example passed by every sample, neither-test intersection empty."""
    return [
        k
        for k, g in groups(rows)
        if all(r["tests"][0] == "pass" and r["tests"] != BOTH for r in g)
    ]


def select(arm, bank, rows, seed, step):
    """Shared random permutation. T promotes covered prompts, same ordering as R otherwise."""
    if arm not in ARMS or not FIRST <= step <= LAST or len(bank) < QUOTA:
        raise ValueError("invalid arm, step or bank")
    triggers = set(opportunities(rows))
    targets = triggers.intersection(bank)
    order = sorted(bank)
    random.Random(f"replay-v1/{seed}/{step}").shuffle(order)
    if arm == "T":
        order.sort(key=lambda k: k not in targets)
    keys = order[:QUOTA] if arm != "S" else []
    chosen = [
        dict(
            id=k[0],
            show=k[1],
            source_step=bank[k]["step"],
            slot=bank[k]["slot"],
            tokens=len(bank[k]["tokens"]),
            hit=k in targets,
        )
        for k in keys
    ]
    hits = sum(x["hit"] for x in chosen)
    assert arm != "T" or hits == min(QUOTA, len(targets))
    return dict(
        triggered=len(triggers),
        covered=len(targets),
        selected=chosen,
        hits=hits,
        fallback=QUOTA - hits if arm == "T" else 0,
        tokens=sum(x["tokens"] for x in chosen),
    )


def strict_score(rows):
    """Binary joint reward. Keep zero-variance groups in the batch denominator."""
    counts = Counter()
    for _, g in groups(rows):
        shown = sum(r["tests"][0] == "pass" for r in g)
        m = sum(r["tests"] == BOTH for r in g)
        sd = (m * (DRAWS - m) / (DRAWS * (DRAWS - 1))) ** 0.5
        counts.update(
            shown=shown,
            both=m,
            active=int(0 < m < DRAWS),
            all_shown=int(shown == DRAWS),
            all_zero=int(m == 0),
            recoverable=int(shown == DRAWS and 0 < m < DRAWS),
            stalled=int(shown == DRAWS and m == 0),
            all_both=int(m == DRAWS),
        )
        for r in g:
            reward = int(r["tests"] == BOTH)
            r.update(
                reward=reward,
                valid="invalid" not in r["tests"],
                size=DRAWS,
                adv=(reward - m / DRAWS) / (sd + 1e-6),
            )
    return dict(counts)
