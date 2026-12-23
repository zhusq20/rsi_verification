"""One frozen-judge arm. Reuse the Tango generator update, with vLLM rollouts."""

from argparse import Namespace
from collections import Counter
from pathlib import Path
import json
import os
import sys
import time
import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM
from core import solve_prompt, last_box, grade, TEMPERATURE
from local import Actor
from slime.utils.types import Sample
from fixed_design import (
    ARMS,
    BASE,
    MODEL,
    design,
    sampling_seed,
    inline_limit,
    evaluation_source,
    K,
    lines,
    read,
    save,
)


def wait_file(file):
    while not file.exists():
        time.sleep(0.4)
    return read(file)


class Solver(Actor):
    def __init__(self, path, plan, resume=0):
        self.plan = plan
        from vllm import LLM

        self.device = "cuda:0"
        self.cfg = Namespace(name="generator")
        self.llm = LLM(
            str(MODEL.resolve()),
            gpu_memory_utilization=float(os.getenv("SOLVER_GPU_FRACTION", "0.26")),
            # A full 4,096-token answer must fit alongside the prompt.
            max_model_len=max(4096, 2048 + plan.get("eval_limit", 0)),
            max_num_seqs=160,
            enable_prefix_caching=False,
            dtype="bfloat16",
            disable_log_stats=True,
            generation_config="vllm",
            seed=plan["seed"],
        )
        self.runner = (
            self.llm.llm_engine.model_executor.driver_worker.worker.model_runner.model
        )
        self.tok = self.llm.get_tokenizer()
        base = AutoModelForCausalLM.from_pretrained(
            MODEL,
            local_files_only=True,
            torch_dtype=torch.bfloat16,
            attn_implementation="sdpa",
        ).to(self.device)
        self.model = PeftModel.from_pretrained(
            base, str(path), is_trainable=True
        ).eval()
        self.params = [p for p in self.model.parameters() if p.requires_grad]
        self.opt = torch.optim.AdamW(self.params, lr=plan["lr"], weight_decay=0.0)
        self.version = resume
        if resume:
            self.opt.load_state_dict(
                torch.load(path / "opt.pt", map_location=self.device, weights_only=True)
            )
        self.loaded = None

    @torch.no_grad()
    def sync(self):
        current = self.digest()
        if self.loaded == current:
            return
        model = self.model.get_base_model()
        weights = {}
        for name, p in model.named_parameters():
            if "lora_" in name:
                continue
            if ".base_layer.weight" in name:
                layer = name.removesuffix(".base_layer.weight")
                mod = model.get_submodule(layer)
                weights[layer + ".weight"] = (
                    p.float() + mod.get_delta_weight("default")
                ).to(torch.bfloat16)
            else:
                weights[name] = p.detach()
        loaded = self.runner.load_weights(weights.items())
        missing = set(dict(self.runner.named_parameters())) - loaded
        if missing:
            raise RuntimeError(f"Missing vLLM weights {sorted(missing)[:3]}")
        for i, layer in enumerate(self.runner.model.layers):
            packed = layer.self_attn.qkv_proj.weight
            for role in ("q", "v"):
                w = weights[f"model.layers.{i}.self_attn.{role}_proj.weight"]
                sl = packed[: len(w)] if role == "q" else packed[-len(w) :]
                if not torch.equal(sl, w):
                    raise RuntimeError("Rollout adapter out of sync")
        self.loaded = current

    @torch.inference_mode()
    def generate(self, questions, step, evaluate):
        from vllm import SamplingParams

        self.sync()
        n = 1 if evaluate else K
        prompts = [
            solve_prompt(self.tok, q["prompt"]) for q in questions for _ in range(n)
        ]
        seed = sampling_seed(self.plan, step)
        limit = self.plan["limit"]
        if evaluate:
            limit = self.plan.get("eval_limit", limit)
        params = [
            SamplingParams(
                n=1,
                temperature=0.0 if evaluate else TEMPERATURE["generator"],
                seed=seed + j,
                top_k=-1,
                top_p=1.0,
                max_tokens=limit,
                stop_token_ids=[self.tok.eos_token_id, self.tok.pad_token_id],
            )
            for j in range(len(prompts))
        ]
        outs = self.llm.generate(prompts, params, use_tqdm=False)
        rows = []
        for j, req in enumerate(outs):
            ans = req.outputs[0]
            q = questions[j // n]
            tail = list(ans.token_ids)
            text = self.tok.decode(tail, skip_special_tokens=True)
            if ans.finish_reason not in ("stop", "length") or not tail:
                raise ValueError("Bad generation")
            row = dict(
                id=q["id"],
                slot=j,
                group=j // n,
                seed=seed + j,
                version=self.version,
                status=ans.finish_reason,
                final=last_box(text),
                length=len(tail),
                response=text,
            )
            if evaluate:
                if self.plan.get("capture_eval"):
                    row["tokens"] = tail
                    row["eval_limit"] = limit
                row["correct"] = bool(
                    ans.finish_reason == "stop" and grade(q["label"], text)
                )
            else:
                row["tokens"] = list(req.prompt_token_ids) + tail
            rows.append(row)
        assert len(rows) == n * len(questions)
        return rows

    def learn(self, answers, rewards):
        samples = []
        counts = Counter(
            r["group"]
            for r, w in zip(answers, rewards, strict=True)
            if w["reward"] is not None
        )
        for r, w in zip(answers, rewards, strict=True):
            assert (
                r["slot"] == w["slot"]
                and r["id"] == w["id"]
                and r["version"] == self.version
            )
            if w["reward"] is None or counts[r["group"]] < 2:
                continue
            samples.append(
                Sample(
                    policy_name="generator",
                    index=len(samples),
                    group_id=len(samples),
                    group_index=r["group"],
                    tokens=r["tokens"],
                    response_length=r["length"],
                    response=r["response"],
                    metadata={"version": self.version},
                    reward=float(w["reward"]),
                )
            )
        self.cfg.global_batch_size = len(samples)
        before = self.digest()
        if samples:
            m = self.update(samples)
        else:
            m = dict(active=0, changed=False, digest=before)
        if not m["changed"]:
            # Checkpoints count rollout batches. Record a skipped optimizer step explicitly.
            self.version += 1
            m["version"] = self.version
        return dict(
            m,
            before=before,
            used=len(samples),
            groups=sum(c >= 2 for c in counts.values()),
        )


def run(root, arm):
    assert arm in ARMS
    out = root / arm
    out.mkdir(exist_ok=True)
    train = read(root / "train.jsonl")
    test = read(root / "eval.jsonl")
    done = 0
    while (out / f"ckpt-{done + 1}/update.json").exists():
        done += 1
    plan = design(root)
    migrated = (root.parent / "math500-4096" / "inline.json").exists()
    if migrated:
        assert evaluation_source(root) != root
        plan = dict(
            plan, eval_limit=inline_limit(root, plan["steps"], plan), capture_eval=True
        )
    initial = plan["initial"]
    size = plan["batch"]
    if len(train) != size * plan["steps"] or len(test) != plan["eval_size"]:
        raise ValueError("Unexpected training or evaluation split size")
    start = root / plan["adapter"] if "dataset" in plan else BASE / "generator"
    path = out / f"ckpt-{done}" if done else start
    last = (
        json.loads((path / "update.json").read_text())
        if done
        else dict(version=0, digest=initial)
    )
    t = time.time()
    policy = Solver(path, plan, last["version"])
    if policy.digest() != last["digest"]:
        raise ValueError("Mismatched adapter")
    print("READY", arm, done, policy.digest(), flush=True)

    def evaluate(step):
        p = out / f"eval-{step}.jsonl"
        if p.exists():
            return
        if migrated:
            assert inline_limit(root, step, plan) == plan["eval_limit"] == 4096
        rows = policy.generate(test, step, True)
        if migrated:
            target = root.parent / "math500-4096" / f"{arm}-{step}"
            longest = max(
                len(
                    policy.tok.encode(
                        solve_prompt(policy.tok, q["prompt"]), add_special_tokens=False
                    )
                )
                for q in test
            )
            assert longest + plan["eval_limit"] <= 6144
            lines(
                target / "outputs.jsonl",
                [{k: v for k, v in r.items() if k != "correct"} for r in rows],
            )
            for r in rows:
                r.pop("tokens")
            save(
                target / "metadata.json",
                dict(
                    source="inline",
                    step=step,
                    arm=arm,
                    adapter=policy.loaded,
                    questions=len(test),
                    max_tokens=plan["eval_limit"],
                    max_input=longest,
                    context=6144,
                    temperature=0.0,
                    device=int(os.environ["CUDA_VISIBLE_DEVICES"]),
                ),
            )
            lines(target / "results.jsonl", rows)
        lines(p, rows)
        print(
            "EVAL",
            step,
            sum(r["correct"] for r in rows),
            len(rows),
            round(time.time() - t),
            flush=True,
        )

    if done in plan["eval_steps"] and done:
        evaluate(done)
    for step in range(done + 1, plan["steps"] + 1):
        d = root / ("bootstrap" if step == 1 else arm)
        f = d / f"answers-{step}.jsonl"
        if not f.exists() and (step != 1 or arm == "baseline"):
            batch = train[(step - 1) * size : step * size]
            lines(f, policy.generate(batch, step, False))
            print("SAMPLED", step, round(time.time() - t), flush=True)
        answers = wait_file(f)
        if step == 1 and arm == "baseline":
            evaluate(0)
        rewards = wait_file(out / f"rewards-{step}.jsonl")
        stats = policy.learn(answers, rewards)
        ckpt = out / f"ckpt-{step}"
        policy.model.save_pretrained(ckpt, safe_serialization=True)
        torch.save(policy.opt.state_dict(), ckpt / "opt.pt")
        save(ckpt / "update.json", stats)
        print("UPDATED", step, stats, round(time.time() - t), flush=True)
        if step in plan["eval_steps"]:
            evaluate(step)
    save(
        out / "complete.json",
        dict(steps=plan["steps"], digest=policy.digest(), elapsed=time.time() - t),
    )


if __name__ == "__main__":
    run(Path(sys.argv[1]), sys.argv[2])
