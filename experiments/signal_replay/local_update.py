"""Counterfactual single-step updates starting from the strict-only trajectory."""

from __future__ import annotations

import ast
import hashlib
import os
import random
import statistics
from collections import defaultdict

from freeze import OUT, PREFIX, SEED, PLAN, batch, load, original, present, source_rows
from selection import (
    BOTH,
    FIRST,
    LAST,
    groups,
    key,
    read,
    records,
    save,
    select,
    sha,
    validate,
)

FOLDER = OUT / "fork" / "S"


def alternatives(bank):
    """Only a syntactically different, double-pass historical response. Never inspect extra tests."""
    from paid_worker import extract

    _, schedule = original()

    def body(r):
        return ast.dump(ast.parse(extract(r)), include_attributes=False)

    initial = {k: body(r) for k, r in bank.items()}
    alt = {}
    for step in range(201, FIRST):
        for r in source_rows(schedule, step):
            k = key(r)
            if r["tests"] == BOTH and k not in alt and body(r) != initial[k]:
                alt[k] = dict(step=step, slot=r["slot"], tokens=r["tokens"])
    return alt


class Anchor:
    """Reusable copies, including Adam step tensors. No extra model or rollout."""

    def __init__(self, master, opt):
        import torch

        self.master = [m.detach().clone() for m in master]
        self.states = [
            {k: v.detach().clone() for k, v in opt.state.get(m, {}).items()}
            for m in master
        ]
        self.cpu = torch.get_rng_state()
        self.gpu = torch.cuda.get_rng_state() if master[0].is_cuda else None
        self.py = random.getstate()

    def restore(self, model, master, opt):
        import torch

        with torch.no_grad():
            torch._foreach_copy_(master, self.master)
            torch._foreach_copy_(list(model.parameters()), self.master)
            for m, snap in zip(master, self.states, strict=True):
                if not snap:
                    opt.state.pop(m, None)
                else:
                    assert opt.state[m].keys() == snap.keys()
                    for k, v in snap.items():
                        opt.state[m][k].copy_(v)
        opt.zero_grad(set_to_none=True)
        model.zero_grad(set_to_none=True)
        torch.set_rng_state(self.cpu)
        if self.gpu is not None:
            torch.cuda.set_rng_state(self.gpu)
        random.setstate(self.py)


def measure(model, inputs, focal, bank, alt, current):
    import torch
    from objective import logits_and_target

    def score(r):
        logits, target = logits_and_target(model, prefix, r["tokens"])
        return -torch.nn.functional.cross_entropy(
            logits.float(), target, reduction="mean"
        ).item()

    with torch.no_grad():
        result = []
        for k in focal:
            prefix = inputs[k[0]]
            value = score(bank[k])
            negatives = [score(r) for r in current[k]]
            other = score(alt[k]) if k in alt else None
            result.append(
                dict(history=value, wrong=statistics.mean(negatives), other=other)
            )
        return result


def raw_hash(model, meta):
    import torch

    state = model.state_dict()
    digest = hashlib.sha256()
    assert set(state) == set(meta["names"]) | {"lm_head.weight"}
    for k in meta["names"]:
        digest.update(state[k].detach().cpu().view(torch.int16).numpy())
    return digest.hexdigest()


def substitute(rows, bank, focal, seed, step):
    """Matched one-step control. Preserve the original row order and score other groups identically."""
    from selection import strict_score

    output = [r.copy() for r in rows]
    rng = random.Random(f"substitute/{seed}/{step}")
    for k, group in groups(output):
        if k not in focal:
            continue
        assert all(r["tests"] != BOTH and r["adv"] == 0 for r in group)
        index = rng.randrange(len(group))
        group[index].update(
            tokens=bank[k]["tokens"],
            tests=bank[k]["tests"],
            response=bank[k]["response"],
            stopped=True,
        )
    strict_score(output)
    return output


def run():
    assert os.environ["REPLAY_GPU_RUN"] and os.environ["CUDA_VISIBLE_DEVICES"].isdigit()
    import torch
    from rollout import prompt
    from slime_hidden import policy_loss
    from objective import update
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from weights import restore

    torch.cuda.set_device(0)
    assert (
        torch.cuda.device_count() == 1
        and os.environ["FLASH_ATTENTION_DETERMINISTIC"] == "1"
    )
    torch.manual_seed(SEED)
    plan, pool, schedule, bank = load()
    assert read(OUT / "S/complete.json")["step"] == LAST
    alt = alternatives(bank)
    print("archive", len(bank), "alternatives", len(alt), flush=True)
    tok = AutoTokenizer.from_pretrained(os.environ["MODEL"])
    model = AutoModelForCausalLM.from_pretrained(
        os.environ["MODEL"],
        dtype=torch.bfloat16,
        attn_implementation="flash_attention_2",
        device_map={"": 0},
    ).eval()
    model.load_state_dict(restore("A", FIRST - 1, source=PREFIX), strict=True)
    assert sum(p.numel() for p in model.parameters()) == 1720574976
    master = [torch.nn.Parameter(p.detach().float()) for p in model.parameters()]
    opt = torch.optim.AdamW(master, lr=plan["lr"], weight_decay=0.0, fused=True)
    FOLDER.mkdir(exist_ok=True, parents=True)
    errors = []
    hits = 0
    steps = []
    for step in range(FIRST, LAST + 1):
        source = OUT / "S" / f"batch-{step}.jsonl"
        info = read(OUT / "S" / f"step-{step}.json")
        assert info["batch_sha"] == sha(source)
        rows = records(source)
        qs = batch(schedule, step)
        validate(rows, qs, SEED, step)
        inputs = {k: prompt(tok, present(pool[k], j, j)) for k, j in map(key, qs)}
        current = dict(groups(rows))
        by = {a: select(a, bank, rows, SEED, step)["selected"] for a in "SRT"}
        focal = [key(item) for item in by["T"] if item["hit"]]
        assert all(
            all(
                r["adv"] == 0 and r["tests"][0] == "pass" and r["tests"] != BOTH
                for r in current[k]
            )
            for k in focal
        )

        def advance(arm):
            replay = []
            for k, j in map(key, by.get(arm, [])):
                replay.append(
                    (prompt(tok, present(pool[k], j, j)), bank[k, j]["tokens"])
                )
            return update(
                model,
                inputs,
                substitute(rows, bank, focal, SEED, step) if arm == "H" else rows,
                replay,
                master,
                opt,
                policy_loss,
                plan["replay_weight"],
            )

        values = {}
        stats = {}
        if focal:
            anchor = Anchor(master, opt)
            values["pre"] = measure(model, inputs, focal, bank, alt, current)
            for arm in ("R", "T", "H"):
                stats[arm] = advance(arm)
                values[arm] = measure(model, inputs, focal, bank, alt, current)
                anchor.restore(model, master, opt)
            del anchor
            if step == FIRST or not hits:
                assert values["pre"] == measure(
                    model, inputs, focal, bank, alt, current
                )
            hits += len(focal)
        stats["S"] = advance("S")
        if focal:
            values["S"] = measure(model, inputs, focal, bank, alt, current)
        delta = abs(stats["S"]["norm"] - info["update"]["norm"])
        errors.append(delta)
        assert stats["S"]["active"] == info["update"]["active"]
        obs = [
            dict(
                id=k[0],
                show=k[1],
                other_step=alt[k]["step"] if k in alt else None,
                other_slot=alt[k]["slot"] if k in alt else None,
                **{a: v[i] for a, v in values.items()},
            )
            for i, k in enumerate(focal)
        ]
        record = dict(
            step=step,
            obs=obs,
            stats=stats,
            diff_norm=delta,
            batch_sha=info["batch_sha"],
        )
        path = FOLDER / f"step-{step}.json"
        save(path, record, freeze=True)
        steps.append(sha(path))
        print(
            "one step",
            step,
            len(focal),
            "total",
            hits,
            "strict norm difference",
            delta,
            flush=True,
        )
    meta = read(OUT / "S" / f"model-{LAST}.json")
    actual = raw_hash(model, meta)
    save(
        FOLDER / "verification.json",
        dict(
            plan_sha=sha(PLAN),
            replay_hash=actual,
            online_hash=meta["raw"],
            max_norm_diff=max(errors),
            step_sha=steps,
            n=hits,
            exact=actual == meta["raw"],
        ),
        freeze=True,
    )
    assert actual == meta["raw"] and max(errors) == 0, (
        "Check dynamics before interpreting forks"
    )
    save(
        FOLDER / "summary.json",
        dict(exact=True, sha=sha(FOLDER / "verification.json"), n=hits),
        freeze=True,
    )


def summarize():
    from diagnostics import RESULTS, write_csv

    folder = RESULTS / f"pilot-{SEED}"
    folder.mkdir(exist_ok=True, parents=True)
    proof = read(FOLDER / "verification.json")
    assert (
        proof["exact"]
        and proof["replay_hash"] == proof["online_hash"]
        and proof["max_norm_diff"] == 0
    )
    rows = []
    for s, expected in enumerate(proof["step_sha"], start=FIRST):
        f = FOLDER / f"step-{s}.json"
        assert sha(f) == expected
        for r in read(f)["obs"]:
            out = dict(
                step=s,
                id=r["id"],
                show=r["show"],
                other_step=r["other_step"],
                other_slot=r["other_slot"],
            )
            for a in ("pre", "S", "R", "T", "H"):
                vals = r[a]
                for k, v in vals.items():
                    out[f"{a}_{k}"] = v
                for k in ("history", "other"):
                    out[f"{a}_{k}_gap"] = (
                        None if vals[k] is None else vals[k] - vals["wrong"]
                    )
            rows.append(out)
    assert len(rows) == proof["n"] and len(proof["step_sha"]) == 100
    save(folder / "one-step-check.json", proof, freeze=True)
    write_csv(folder / "one-step.csv", rows)
    aggregates = []
    for metric in ("history_gap", "history", "wrong", "other_gap", "other"):
        for a, b in (
            ("T", "R"),
            ("T", "S"),
            ("R", "S"),
            ("T", "pre"),
            ("R", "pre"),
            ("S", "pre"),
            ("H", "S"),
            ("H", "T"),
        ):
            for unit in ("step", "id"):
                vals = defaultdict(list)
                for r in rows:
                    x, y = r[f"{a}_{metric}"], r[f"{b}_{metric}"]
                    if x is not None:
                        vals[r[unit]].append(x - y)
                if not vals:
                    continue
                d = [statistics.mean(g) for g in vals.values()]
                row = dict(
                    metric=metric,
                    left=a,
                    right=b,
                    unit=unit,
                    n=len(d),
                    events=sum(map(len, vals.values())),
                    mean=statistics.mean(d),
                    median=statistics.median(d),
                    positive=sum(x > 0 for x in d),
                    negative=sum(x < 0 for x in d),
                )
                aggregates.append(row)
                if unit == "step" and a == "T" and b == "R":
                    print(row)
    write_csv(folder / "one-step-summary.csv", aggregates)


if __name__ == "__main__":
    import sys

    if "summarize" in sys.argv:
        summarize()
    else:
        run()
