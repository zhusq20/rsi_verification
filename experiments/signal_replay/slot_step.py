"""Replay the logged R and T paths exactly and leave out one supervised item at a time.

The current examples and all unremoved losses retain their original coefficients.
No audit labels, generation or decisions from subsequent steps enter an update.
"""

import argparse
import ast
from collections import Counter
import os

from freeze import batch, load, OUT, SEED, HERE, PREFIX, PLAN, present
from local_update import Anchor, raw_hash
from paid_worker import extract
from selection import FIRST, LAST, key, read, records, save, sha, select, validate

STUDY = HERE / "protocol/SLOT_STEP_zh.md"
CONFIG = HERE / "protocol/slot-step-42.json"
FOLDER = OUT / "fork/slot"
DEST = HERE / "results/slot-step"
A = OUT / "probe/A"
CELLS = ("none", "only0", "only1", "swap", "both")


def declared():
    assert SEED == 42 and sha(PLAN) == sha(OUT / "plan.json")
    plan = read(PLAN)
    assert plan["replay_weight"] == 2 / 32 and plan["quota"] == 2
    assert plan["bank_sha256"] == sha(OUT / "bank.jsonl")
    folder = read(A / "identity.json")
    assert folder["arm"] == "A" and folder["step"] == 300
    assert folder["meta"] == plan["source_meta_sha256"] and folder["plan_sha"] == sha(
        PLAN
    )
    return dict(
        protocol=sha(STUDY),
        plan=sha(PLAN),
        baseline=sha(A / "summary.json"),
        models={m: sha(OUT / f"{m}/model-400.json") for m in "RT"},
        steps={
            m: [sha(OUT / f"{m}/step-{i}.json") for i in range(FIRST, LAST + 1)]
            for m in "RT"
        },
        scripts={
            k: sha(HERE / k)
            for k in (
                "slot_step.py",
                "local_update.py",
                "selection.py",
                "objective.py",
                "freeze.py",
            )
        },
    )


def alternative():
    expected = read(A / "summary.json")["files"]
    result = {}
    for part in range(16):
        path = A / f"part-{part}.jsonl"
        assert sha(path) == expected[path.name]
        for r in records(path):
            k, v = r["id"].rsplit("-", 1)
            assert bool(extract(r)) == r["valid"]
            result[k, int(v)] = r
    assert len(result) == 800
    return result


def treatment(arm, rows, step, bank):
    assert arm in ("R", "T")
    own = read(OUT / f"{arm}/step-{step}.json")["replay"]
    assert own == select(arm, bank, rows, SEED, step)
    other = "R" if arm == "T" else "T"
    alt = read(OUT / f"{other}/step-{step}.json")["replay"]
    if arm == "T":
        assert [key(r) for r in alt["selected"]] == [
            key(r) for r in select("R", bank, rows, SEED, step)["selected"]
        ]
    full, swap = ([key(r) for r in v["selected"]] for v in (own, alt))
    assert len(set(full)) == len(set(swap)) == 2
    seats = dict(none=[], only0=full[0:1], only1=full[1:2], swap=swap, both=full)
    return seats, list(dict.fromkeys(full + swap))


def prepare_inputs(bank, pool):
    from rollout import prompt
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(os.environ["MODEL"])
    prompts = {
        (k, v): prompt(tok, present(p, v, v)) for k, p in pool.items() for v in (0, 1)
    }
    alt = alternative()
    eligible = {}
    for q, old in bank.items():
        a = alt[q]
        k, v = q
        longest = max(len(prompts[k, j]) for j in (v, 1 - v))
        assert len(old["tokens"]) + longest <= 4096 and old["stopped"]
        assert tok.decode(old["tokens"], skip_special_tokens=True) == old["response"]
        same = extract(old) == extract(a)
        if not a["stopped"]:
            reason = "cutoff"
        elif not a["valid"]:
            reason = "invalid"
        elif same:
            reason = "same"
        elif len(a["tokens"]) + longest > 4096:
            reason = "length"
        else:
            assert tok.decode(a["tokens"], skip_special_tokens=True) == a["response"]
            reason = "ok"
        tree = reason == "ok" and ast.dump(ast.parse(extract(a))) != ast.dump(
            ast.parse(extract(old))
        )
        eligible[q] = dict(
            id=k,
            show=v,
            alternative=reason,
            tree_different=bool(tree),
            n_h=len(old["tokens"]),
            n_a=len(a["tokens"]),
            longest=longest,
        )
    return prompts, alt, eligible


def validate_inputs(prepare):
    assert not os.environ["CUDA_VISIBLE_DEVICES"]
    config = declared()
    _, pool, order, bank = load()
    _, _, eligible = prepare_inputs(bank, pool)
    stats = {}
    for m in "RT":
        tally = Counter()
        for i in range(FIRST, LAST + 1):
            p = OUT / f"{m}/batch-{i}.jsonl"
            assert sha(p) == read(OUT / f"{m}/step-{i}.json")["batch_sha"]
            rows = records(p)
            validate(rows, batch(order, i), SEED, i)
            cells, union = treatment(m, rows, i, bank)
            tally.update(eligible[q]["alternative"] for q in cells["both"])
            tally.update(
                tree=sum(eligible[q]["tree_different"] for q in cells["both"]),
                common=4 - len(union),
                unique=len(union) - 2,
                swaps=int(len(union) > 2),
                permuted=int(len(union) == 2 and cells["both"] != cells["swap"]),
            )
        assert tally["unique"] == 75 and tally["common"] == 125
        stats[m] = dict(tally)
    config.update(eligibility=[eligible[q] for q in sorted(bank)], stats=stats)
    if prepare:
        save(CONFIG, config, freeze=True)
    assert config == read(CONFIG)
    print(
        stats,
        "maximum length",
        max(
            r["longest"] + max(r["n_h"], r["n_a"] if r["alternative"] == "ok" else 0)
            for r in eligible.values()
        ),
    )


def run(arm):
    assert os.environ["REPLAY_GPU_RUN"] and os.environ["CUDA_VISIBLE_DEVICES"].isdigit()
    import torch
    from objective import logits_and_target, update
    from slime_hidden import policy_loss
    from transformers import AutoModelForCausalLM
    from weights import restore

    torch.cuda.set_device(0)
    assert (
        torch.cuda.device_count() == 1
        and os.environ["FLASH_ATTENTION_DETERMINISTIC"] == "1"
    )
    torch.manual_seed(SEED)
    meta = read(CONFIG)
    for k, v in declared().items():
        assert meta[k] == v
    plan, pool, schedule, bank = load()
    prompts, alt, eligible = prepare_inputs(bank, pool)
    assert meta["eligibility"] == [eligible[q] for q in sorted(bank)]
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

    @torch.no_grad()
    def score(q, row):
        logits, target = logits_and_target(model, prompts[q], row["tokens"])
        return -torch.nn.functional.cross_entropy(
            logits.float(), target, reduction="mean"
        ).item()

    def measure(queries):
        values = []
        for q in queries:
            k, v = q
            own = [score((k, j), bank[q]) for j in (v, 1 - v)]
            other = (
                [score((k, j), alt[q]) for j in (v, 1 - v)]
                if eligible[q]["alternative"] == "ok"
                else None
            )
            values.append(dict(history=own, alternative=other))
        return values

    folder = FOLDER / arm
    folder.mkdir(parents=True, exist_ok=True)
    config = sha(CONFIG)
    hashes = []
    for step in range(FIRST, LAST + 1):
        p = OUT / f"{arm}/batch-{step}.jsonl"
        ref = read(OUT / f"{arm}/step-{step}.json")
        assert sha(p) == ref["batch_sha"]
        rows = records(p)
        qs = batch(schedule, step)
        validate(rows, qs, SEED, step)
        seats, items = treatment(arm, rows, step, bank)
        inputs = {k: prompts[k, v] for k, v in map(key, qs)}
        indices = {name: [items.index(q) for q in seq] for name, seq in seats.items()}
        path = folder / f"step-{step}.json"

        def train(name):
            replay = [(prompts[q], bank[q]["tokens"]) for q in seats[name]]
            return update(
                model, inputs, rows, replay, master, opt, policy_loss, len(replay) / 32
            )

        if path.exists():
            result = read(path)
            assert result["manifest"] == config and result["batch"] == ref["batch_sha"]
            assert (
                result["specs"] == [eligible[q] for q in items]
                and result["cells"] == indices
            )
            assert train("both") == ref["update"] == result["stats"]["both"]
        else:
            anchor = Anchor(master, opt)
            values = {"pre": measure(items)}
            stats = {}
            for name in CELLS[:-1]:
                if name == "swap" and seats[name] == seats["both"]:
                    continue
                stats[name] = train(name)
                values[name] = measure(items)
                anchor.restore(model, master, opt)
            del anchor
            if step == FIRST:
                assert values["pre"] == measure(items)
            stats["both"] = train("both")
            assert stats["both"] == ref["update"]
            values["both"] = measure(items)
            if "swap" not in stats:
                stats["swap"] = stats["both"]
                values["swap"] = values["both"]
            for n in CELLS:
                assert stats[n]["replay_nll"] == [
                    -values["pre"][j]["history"][0] for j in indices[n]
                ]
            result = dict(
                manifest=config,
                arm=arm,
                batch=ref["batch_sha"],
                step=step,
                specs=[eligible[q] for q in items],
                cells=indices,
                values=values,
                stats=stats,
            )
            save(path, result, freeze=True)
        hashes.append(sha(path))
        print("slot", arm, step, "prompts", len(items), flush=True)
    expected = read(OUT / f"{arm}/model-400.json")
    final = raw_hash(model, expected)
    assert expected["raw"] == final
    save(
        folder / "summary.json",
        dict(manifest=config, arm=arm, steps=hashes, raw=final, exact=True),
        freeze=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("action", choices=("prepare", "verify", "R", "T"))
    a = p.parse_args()
    if a.action in ("prepare", "verify"):
        validate_inputs(a.action == "prepare")
    else:
        run(a.action)
