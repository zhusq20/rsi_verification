"""Dual-policy RL Tango baseline, full-parameter local backend."""

import argparse
import json
import os
from pathlib import Path
import subprocess
import time
import torch

from core import load_questions, SLIME_REV
from paper_backend import Engine, Policy
from paper_rewards import grade, score, STEP, verifier_adv, solver_adv
from paper_sft import DATA, MODEL, AUTHOR, prompt, read

REV = "411ed834e1c99a41b8165e588f446c423a35bfc3"


def plan(warmup, cycles):
    return ["warmup"] * warmup + [
        "generator",
        "generator",
        "generator",
        "verifier",
    ] * cycles


def metrics(rows):
    stats = dict(tp=0, tn=0, fp=0, fn=0, invalid=0)
    for r in rows:
        d = r["decision"]
        key = (
            "invalid"
            if d is None
            else ("t" if d == r["truth"] else "f") + ("p" if d else "n")
        )
        stats[key] += 1
    for rate, err, ok in [("fpr", "fp", "tn"), ("fnr", "fn", "tp")]:
        n = stats[err] + stats[ok]
        stats[rate] = stats[err] / n if n else None
    return dict(
        stats,
        n=len(rows),
        aligned=sum(r["aligned"] for r in rows),
        format=sum(r["format"] for r in rows) / len(rows),
        verifier_truncated=sum(r["v_truncated"] for r in rows),
    )


def collect(engine, g, v, questions, mode, fixed=None):
    greedy = mode == "eval"
    ng, nv = (5, 1) if mode == "generator" else ((1, 1) if greedy else (1, 5))
    tok = engine.tok
    if fixed is None:
        answers = engine.sample(
            g, [prompt(tok, r["prompt"]) for r in questions], ng, greedy
        )
    else:
        answers = fixed
    prompts = []
    truths = []
    for a in answers:
        q = questions[a.group_index]
        truths.append(grade(q["label"], a.response))
        prompts.append(
            prompt(tok, q["prompt"], a.response, len(STEP.findall(a.response)))
        )
    votes = engine.sample(v, prompts, nv, greedy)
    records = []
    for s in votes:
        i = s.group_index
        a = answers[i]
        record = score(a.response, s.response, truths[i])
        record.update(
            id=questions[a.group_index]["id"],
            answer_index=i,
            truth=truths[i],
            review=s.response,
            v_truncated=s.status.value == "truncated",
            vtokens=s.response_length,
        )
        records.append(record)
    assert len(records) == ng * nv * len(questions)
    return answers, votes, records


def save_policy(net, path):
    # Save inference precision without replacing FP32 optimizer parameters.
    state = {
        k: v.detach().to(dtype=torch.bfloat16, device="cpu")
        for k, v in net.state_dict().items()
    }
    if net.config.tie_word_embeddings:
        state.pop("lm_head.weight", None)
    net.save_pretrained(path, state_dict=state, safe_serialization=True)


def run(args):
    out = args.out
    assert (args.sft / "done").exists()
    for path, rev in [(AUTHOR, REV), (os.environ["SLIME_N_ROOT"], SLIME_REV)]:
        assert (
            subprocess.check_output(
                ["git", "-C", path, "rev-parse", "HEAD"], text=True
            ).strip()
            == rev
        )
    out.mkdir(parents=True, exist_ok=False)
    torch.manual_seed(42)
    modes = plan(args.warmup, args.cycles)
    train = read(DATA / "eurus_rl.jsonl")[: args.batch * len(modes)]
    test = load_questions(DATA / "test.parquet", 43)[: args.eval_size]
    assert len(train) == args.batch * len(modes)
    for name, rows in [("train", train), ("eval", test)]:
        (out / (name + ".jsonl")).write_text(
            "".join(json.dumps(r) + "\n" for r in rows)
        )
    (out / "settings.json").write_text(
        json.dumps(
            dict(
                vars(args),
                author=REV,
                grader="author",
                slime=SLIME_REV,
                noise=0,
                model=str(MODEL),
                lr=1e-6,
                kl=0.001,
                entropy=0.001,
                gamma=0.8,
                temperature=1,
                top_p=1,
                ema=0.8,
                rollouts=5,
                plan=modes,
            ),
            default=str,
            indent=2,
        )
    )
    engine = Engine()
    g = Policy("generator", args.sft, "cuda:1")
    v = Policy("verifier", MODEL, "cuda:2")
    print("Both full policies and references ready", flush=True)
    ema = None

    def execute(stage, mode, qs, fixed=None):
        nonlocal ema
        start = time.monotonic()
        versions = [g.version, v.version]
        ans, votes, rec = collect(engine, g, v, qs, mode, fixed)
        trace = dict(
            stage=stage,
            mode=mode,
            versions=versions,
            answers=[
                dict(
                    solution=a.response,
                    id=qs[a.group_index]["id"],
                    version=a.metadata["version"],
                    truncated=a.status.value == "truncated",
                    length=a.response_length,
                )
                for a in ans
            ],
            reviews=rec,
        )
        (out / (stage + ".json")).write_text(json.dumps(trace))
        stats = dict(
            stage=stage,
            mode=mode,
            versions=versions,
            **metrics(rec),
            correct=sum(r["truth"] for r in rec[:: len(rec) // len(ans)]),
            answers=len(ans),
            solver_truncated=sum(s.status.value == "truncated" for s in ans),
        )
        if mode == "generator":
            alpha = 0.1 * (0.001 / 0.1) ** (g.version / max(1, 3 * args.cycles - 1))
            adv = solver_adv(engine.tok, ans, rec, alpha)
            stats.update(alpha=alpha, update=g.update(ans, adv))
        elif mode != "eval":
            adv, ema, weights = verifier_adv(votes, rec, ema)
            stats.update(ema=ema, weights=weights, update=v.update(votes, adv))
        stats.update(seconds=round(time.monotonic() - start, 2))
        with (out / "metrics.jsonl").open("a") as f:
            print(json.dumps(stats), file=f)
        print(json.dumps(stats), flush=True)
        return ans

    fixed = execute("initial", "eval", test)
    for i, mode in enumerate(modes):
        qs = train[i * args.batch : (i + 1) * args.batch]
        execute(f"step_{i + 1:03}", mode, qs)
        if i + 1 == args.warmup:
            execute("after_warmup", "eval", test, fixed)
            if args.save:
                save_policy(v.net, out / "warmup_verifier")
    execute("final_fixed", "eval", test, fixed)
    execute("final", "eval", test)
    if args.save:
        save_policy(g.net, out / "generator")
        save_policy(v.net, out / "verifier")
    assert g.version == args.cycles * 3 and v.version == args.warmup + args.cycles
    (out / "complete.json").write_text(
        json.dumps(dict(generator=g.version, verifier=v.version))
    )
    torch.distributed.destroy_process_group()
    print("PASS", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument("--sft", type=Path, default=Path("runs/tango/eurus-solver-02"))
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--warmup", type=int, default=40)
    p.add_argument("--cycles", type=int, default=2)
    p.add_argument("--eval-size", type=int, default=32)
    p.add_argument("--save", action="store_true")
    run(p.parse_args())
