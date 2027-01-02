"""Measure likelihood of fixed answers and forced choice in both orders."""

import ast
import math
import os
import sys
from collections import Counter
import numpy as np
from samples import extract
from design import OUT, ARMS, CHECKS, read, save, digest
from evaluate import questions
from metrics import groups, full, partial, lock, output, paired, MODELS


def pair_file():
    return OUT / "candidates.json"


def shape(r):
    return Counter(type(n).__name__ for n in ast.walk(ast.parse(extract(r))))


def select(rows, tok):
    candidates = []
    for r in rows[:32]:
        label = "F" if full(r["scores"]) else "P" if partial(r["scores"]) else None
        if label is None:
            continue
        assert r["stopped"]
        tokens = tok.encode(r["response"], add_special_tokens=False)
        candidate = dict(
            slot=r["slot"],
            response=r["response"],
            body=len(tokens),
            length=r["length"],
            scores=r["scores"],
        )
        candidates.append((label, candidate, shape(r)))
    matches = []
    for label, f, x in candidates:
        if label != "F":
            continue
        for other, p, y in candidates:
            if other != "P" or f["response"] == p["response"]:
                continue
            distance = 1 - sum((x & y).values()) / sum((x | y).values())
            cost = abs(math.log(f["body"] / p["body"])) + distance
            matches.append(
                (cost, dict(F=f, P=p, ast_distance=distance, match_cost=cost))
            )
    if not matches:
        raise ValueError(rows[0]["id"])
    return min(matches, key=lambda pair: pair[0])[1]


def prepare(tok):
    strata = lock()
    pairs = {
        q: dict(split=strata[q]["split"], **select(rows, tok))
        for q, rows in groups("base")
        if strata[q]["eligible"]
    }
    assert len(pairs) == sum(s["eligible"] for s in strata.values())
    if pair_file().exists():
        assert read(pair_file()) == pairs
    else:
        save(pair_file(), pairs)
    return pairs


def tasks_for(pairs, tok):
    from rollout import prompt

    opts = [tok.encode(label, add_special_tokens=False) for label in ["A", "B"]]
    assert all(len(o) == 1 for o in opts)
    for q in questions():
        key = q["id"]
        if key not in pairs:
            continue
        pair = pairs[key]
        prefix = prompt(tok, q)
        probes = {}
        for label in ("F", "P"):
            r = pair[label]
            tail = tok.encode(r["response"], add_special_tokens=False)
            assert len(tail) == r["body"] and len(tail) + len(prefix) <= 4096
            probes[label] = (prefix, tail)
        for order in ["FP", "PF"]:
            msg = (
                "Which of the following two Python programs is more likely to solve the problem correctly on all valid inputs? Answer only A or B.\n\n"
                + q["prompt"]
                + "\n\nProgram A\n"
                + pair[order[0]]["response"]
                + "\n\nProgram B\n"
                + pair[order[1]]["response"]
                + "\n\nAnswer only A or B."
            )
            head = tok.apply_chat_template(
                [dict(role="user", content=msg)],
                add_generation_prompt=True,
                enable_thinking=False,
            )
            if len(head) < 4096:
                probes[order] = (head, [o[0] for o in opts])
        yield key, probes


def score(model, tasks):
    import torch

    scores = {}
    with torch.inference_mode():
        for key, probes in tasks:
            r = {}
            for name, (head, tail) in probes.items():
                choice = len(name) == 2
                ids = torch.tensor(
                    [head if choice else head + tail[:-1]], device="cuda"
                )
                logits = model(
                    input_ids=ids,
                    use_cache=False,
                    logits_to_keep=1 if choice else len(tail),
                ).logits[0]
                if choice:
                    vals = logits[0, tail].float() / 0.75
                    r[name] = float((vals[0] - vals[1]) * (1 if name == "PF" else -1))
                else:
                    logp = -torch.nn.functional.cross_entropy(
                        logits.float() / 0.75,
                        torch.tensor(tail, device="cuda"),
                        reduction="none",
                    )
                    r[name] = float(logp.sum())
                    r[name + "_mean"] = float(logp.mean())
                del logits
            r["tilt"] = r["P"] - r["F"]
            r["tilt_mean"] = r["P_mean"] - r["F_mean"]
            if "FP" in r and "PF" in r:
                r["choose_partial"] = (
                    sum(1 / (1 + math.exp(-r[k])) for k in ("FP", "PF")) / 2
                )
                r["margin"] = (r["FP"] + r["PF"]) / 2
            assert all(math.isfinite(v) for v in r.values())
            scores[key] = r
    return scores


def score_path(model, step):
    return OUT / model / f"probes-{step}.json"


def run(todo):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from weights import load_state

    tok = AutoTokenizer.from_pretrained(os.environ["MODEL"])
    pairs = read(pair_file()) if pair_file().exists() else prepare(tok)
    tasks = list(tasks_for(pairs, tok))
    h = digest(pair_file())
    model = None
    for job in todo:
        arm, n = job.split("-")
        step = int(n)
        assert (arm == "base" and step == 0 and model is None) or (
            arm in ARMS and step in CHECKS
        )
        path = score_path(arm, step)
        if path.exists():
            assert read(path)["candidates"] == h
            continue
        if model is None:
            model = AutoModelForCausalLM.from_pretrained(
                os.environ["MODEL"],
                torch_dtype=torch.bfloat16,
                attn_implementation="flash_attention_2",
                device_map={"": 0},
            ).eval()
        if step:
            model.load_state_dict(load_state(arm, step))
        vals = score(model, tasks)
        save(path, dict(arm=arm, step=step, candidates=h, values=vals))
        print("SCORED", arm, step, len(vals), flush=True)


def report(steps=CHECKS):
    pairs = read(pair_file())
    h = digest(pair_file())
    av = []
    diff = []
    for step in steps:
        all_scores = []
        for m in MODELS:
            d = read(score_path(m, 0 if m == "base" else step))
            assert d["candidates"] == h and set(d["values"]) == set(pairs)
            all_scores.append(d["values"])
        for split in ("train", "test"):
            for metric in ["tilt", "tilt_mean", "choose_partial", "margin"]:
                keys = [
                    k
                    for k, p in pairs.items()
                    if p["split"] == split and metric in all_scores[0][k]
                ]
                if not keys:
                    continue
                data = np.array([[d[k][metric] for d in all_scores] for k in keys])
                av.append(
                    dict(
                        split=split,
                        step=step,
                        metric=metric,
                        n=len(keys),
                        **dict(zip(MODELS, data.mean(axis=0))),
                    )
                )
                diff.extend(paired(data[:, :, None], [metric], split=split, step=step))
    output(OUT / "probe-means.csv", av)
    output(OUT / "probe-contrasts.csv", diff)


if __name__ == "__main__":
    if sys.argv[1:] == ["report"]:
        report()
    else:
        run(sys.argv[1:])
