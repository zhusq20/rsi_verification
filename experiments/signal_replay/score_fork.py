"""One-step changes from a common S state, including untouched prompts and copied pairs.

No rollout or policy feedback. The historical programs and the two displays of
the original 25 copied programs are teacher-forced measurements only in WUMS.
"""

import argparse
from collections import Counter
import os
import statistics

from comparison_flow import classify
from diagnostics import SCORES, table
from evaluate_p0 import tasks
from factorial import assign, verify as scoring_identity
from freeze import HERE, OUT, PLAN, PREFIX, SEED, batch, load, present
from local_update import Anchor, FOLDER as LOCAL, raw_hash
from selection import (
    FIRST,
    LAST,
    BOTH,
    groups,
    key,
    records,
    read,
    save,
    select,
    sha,
    validate,
)

DESIGN = HERE / "protocol/SCORING_STEP_zh.md"
FOLDER = OUT / "fork/score"
DEST = HERE / "results/scoring-step"
MANIFEST = HERE / "protocol/scoring-step-42.json"
CELLS = "WUMS"
LABELS = ("before", *CELLS)
TEMPS = (1.0, 0.75)


def declared():
    scoring_identity()
    previous = read(LOCAL / "verification.json")
    assert previous["exact"] and previous["max_norm_diff"] == 0
    assert previous["online_hash"] == read(OUT / "S/model-400.json")["raw"]
    assert SEED == 42
    return dict(
        plan=sha(PLAN),
        protocol=sha(DESIGN),
        fork=sha(LOCAL / "verification.json"),
        behavior=sha(SCORES / "behavior.csv"),
        dev=sha(PREFIX / "evaluation/A-300/summary.json"),
        conditions=list(CELLS),
        temperatures=list(TEMPS),
        scripts={
            f: sha(HERE / f)
            for f in (
                "score_fork.py",
                "local_update.py",
                "objective.py",
                "selection.py",
                "factorial.py",
            )
        },
    )


def sources():
    ids = [
        r["id"]
        for r in table(SCORES / "behavior.csv")
        if r["model"] == "A" and int(r["confirmed"])
    ]
    assert len(ids) == len(set(ids)) == 25
    d = PREFIX / "evaluation/A-300"
    summary = read(d / "summary.json")
    raw = {}
    for i in range(8):
        p = d / f"part-{i}.jsonl"
        assert sha(p) == summary["files"][p.name]
        raw.update({r["id"]: r for r in records(p)})
    items = {r["id"]: r for r in tasks()}
    assert set(raw) == set(items)
    pairs = {}
    for k in ids:
        names = [f"{k}-{j}" for j in (0, 1)]
        g = [raw[v] for v in names]
        assert all(
            r["valid"]
            and r["stopped"]
            and r["tests"][0] == "pass"
            and r["tests"][1] != "pass"
            for r in g
        )
        assert g[0]["tokens"] != g[1]["tokens"]
        pairs[k] = ([items[v] for v in names], [r["tokens"] for r in g])
    return pairs


def variants(rows):
    out = {}
    for m in CELLS:
        copy = [r.copy() for r in rows]
        assign(copy, m)
        out[m] = copy
    assert out["S"] == rows
    for r in zip(*(out[m] for m in CELLS), strict=True):
        w, u, a, s = [q["adv"] for q in r]
        assert abs(w + s - u - a) < 1e-12
    return out


def batch_specs(rows, bank):
    specs = []
    for pair, g in groups(rows):
        w = [int(r["tests"][0] == "pass") for r in g]
        b = [int(r["tests"] == BOTH) for r in g]
        label = classify(sum(w), sum(b))
        if label not in ("gained", "lost", "reordered", "same", "tie_rejected"):
            continue
        specs.append(
            dict(
                id=pair[0],
                show=pair[1],
                shown=w,
                joint=b,
                kind=label,
                history=label == "tie_rejected" and pair in bank,
            )
        )
    return specs


def run():
    assert os.environ["REPLAY_GPU_RUN"] and os.environ["CUDA_VISIBLE_DEVICES"].isdigit()
    assert declared() == read(MANIFEST)
    import torch
    from rollout import prompt
    from slime_hidden import policy_loss
    from objective import logits_and_target, update
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from weights import restore

    torch.cuda.set_device(0)
    assert (
        torch.cuda.device_count() == 1
        and os.environ["FLASH_ATTENTION_DETERMINISTIC"] == "1"
    )
    torch.manual_seed(SEED)
    plan, pool, schedule, bank = load()
    previous = read(LOCAL / "verification.json")
    tok = AutoTokenizer.from_pretrained(os.environ["MODEL"])
    dev = {k: ([prompt(tok, q) for q in qs], ys) for k, (qs, ys) in sources().items()}
    assert (
        max(len(x) + len(y) for xs, ys in dev.values() for x in xs for y in ys) == 1081
    )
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
    FOLDER.mkdir(parents=True, exist_ok=True)
    anchor_id = sha(MANIFEST)

    @torch.no_grad()
    def score(x, y, dual):
        logits, target = logits_and_target(model, x, y)
        logits = logits.float()
        result = [
            -torch.nn.functional.cross_entropy(logits, target, reduction="mean").item()
        ]
        if dual:
            result.append(
                -torch.nn.functional.cross_entropy(
                    logits / 0.75, target, reduction="mean"
                ).item()
            )
        return result

    def copied():
        return {
            k: [score(x, y, False)[0] for x in xs for y in ys]
            for k, (xs, ys) in dev.items()
        }

    steps = []
    previous_copies = None
    seen = Counter()
    for step in range(FIRST, LAST + 1):
        info = read(OUT / f"S/step-{step}.json")
        src = OUT / f"S/batch-{step}.jsonl"
        assert info["batch_sha"] == sha(src)
        rows = records(src)
        qs = batch(schedule, step)
        validate(rows, qs, SEED, step)
        by = dict(groups(rows))
        arms = variants(rows)
        input_ids = {k: prompt(tok, present(pool[k], v, v)) for k, v in map(key, qs)}
        specs = batch_specs(rows, bank)
        event_file = LOCAL / f"step-{step}.json"
        assert sha(event_file) == previous["step_sha"][step - FIRST]
        ref = read(event_file)
        assert ref["batch_sha"] == info["batch_sha"]
        hits = [key(r) for r in ref["obs"]]
        seen.update(r["kind"] for r in specs)
        seen.update(
            history=sum(v["history"] for v in specs),
            prior_steps=int(bool(hits)),
            prior_hits=len(hits),
        )
        dest = FOLDER / f"step-{step}.json"

        def train(cell):
            supervised = []
            if cell in ("R", "T"):
                selected = select(cell, bank, rows, SEED, step)["selected"]
                if cell == "T":
                    assert [key(r) for r in selected if r["hit"]] == hits
                for k, v in map(key, selected):
                    supervised.append(
                        (prompt(tok, present(pool[k], v, v)), bank[k, v]["tokens"])
                    )
            return update(
                model,
                input_ids,
                arms.get(cell, rows),
                supervised,
                master,
                opt,
                policy_loss,
                plan["replay_weight"],
            )

        def measure(spec):
            k = key(spec)
            g = by[k]
            prefix = input_ids[k[0]]
            values = [score(prefix, r["tokens"], True) for r in g]
            if spec["history"]:
                values.append(score(prefix, bank[k]["tokens"], True))
            return values

        if dest.exists():
            result = read(dest)
            assert (
                result["source"] == info["batch_sha"]
                and result["manifest"] == anchor_id
            )
            assert (
                result["specs"] == specs
                and train("S") == info["update"] == result["stats"]["S"]
            )
        else:
            anchor = Anchor(master, opt)
            values = {"before": [measure(g) for g in specs]}
            fixed = {"before": copied() if previous_copies is None else previous_copies}
            stats = {}
            for cell in ("W", "U", "M", *(("R", "T") if hits else ())):
                stats[cell] = train(cell)
                if cell in ("R", "T"):
                    assert stats[cell] == ref["stats"][cell]
                    values[cell] = [measure(g) if key(g) in hits else [] for g in specs]
                else:
                    values[cell] = [measure(g) for g in specs]
                fixed[cell] = copied()
                anchor.restore(model, master, opt)
            del anchor
            if step == FIRST:
                assert fixed["before"] == copied()
                assert values["before"] == [measure(g) for g in specs]
            stats["S"] = train("S")
            assert stats["S"] == info["update"] == ref["stats"]["S"]
            values["S"] = [measure(g) for g in specs]
            fixed["S"] = copied()
            for a, b in (("W", "U"), ("M", "S"), ("W", "M"), ("U", "S")):
                if [r["adv"] for r in arms[a]] == [r["adv"] for r in arms[b]]:
                    assert (
                        stats[a] == stats[b]
                        and values[a] == values[b]
                        and fixed[a] == fixed[b]
                    )
            result = dict(
                manifest=anchor_id,
                step=step,
                source=info["batch_sha"],
                specs=specs,
                values=values,
                stats=stats,
                copies=fixed,
            )
            for r in ref["obs"]:
                j = next(i for i, g in enumerate(specs) if key(g) == key(r))
                for cell in ("S", "R", "T", "before"):
                    v = values[cell][j]
                    last = r["pre" if cell == "before" else cell]
                    assert (
                        v[4][0] == last["history"]
                        and statistics.mean(x[0] for x in v[:4]) == last["wrong"]
                    )
            save(dest, result, freeze=True)
        if previous_copies is not None:
            assert result["copies"]["before"] == previous_copies
        previous_copies = result["copies"]["S"]
        steps.append(sha(dest))
        print("score fork", step, len(specs), len(hits), flush=True)
    counts = dict(
        gained=227,
        lost=519,
        reordered=96,
        same=170,
        tie_rejected=905,
        history=127,
        prior_steps=66,
        prior_hits=100,
    )
    assert dict(seen) == counts
    meta = read(OUT / "S/model-400.json")
    result = raw_hash(model, meta)
    assert result == meta["raw"]
    save(
        FOLDER / "summary.json",
        dict(exact=True, manifest=anchor_id, steps=steps, counts=counts, raw=result),
        freeze=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["verify", "prepare", "run"])
    args = parser.parse_args()
    if args.action == "run":
        run()
    else:
        assert not os.environ["CUDA_VISIBLE_DEVICES"]
        pairs = sources()
        config = declared()
        _, pool, schedule, bank = load()
        counts = Counter()
        for step in range(FIRST, LAST + 1):
            rows = records(OUT / f"S/batch-{step}.jsonl")
            validate(rows, batch(schedule, step), SEED, step)
            by = variants(rows)
            counts.update(s["kind"] for s in batch_specs(rows, bank))
        print("verified", len(pairs), counts)
        if args.action == "prepare":
            save(MANIFEST, config, freeze=True)
        assert read(MANIFEST) == config
