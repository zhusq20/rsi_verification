"""In-process Transformers/LoRA backend for a memory-bounded slime-n baseline."""

import argparse
import hashlib
import json
import os
import subprocess
from pathlib import Path

import torch
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig
from slime.utils.ppo_utils import compute_policy_loss, get_grpo_returns
from slime.utils.types import Sample

from slime.utils.dp_schedule import build_dp_schedule
from core import (
    TEMPERATURE,
    HF_REV,
    ROLES,
    SLIME_REV,
    check_prompt,
    feedback,
    normalize,
    policies,
    prepare_data,
    solve_prompt,
    summary,
)


class Actor:
    def __init__(self, cfg, device):
        self.cfg = cfg
        self.device = device
        base = AutoModelForCausalLM.from_pretrained(
            cfg.hf_checkpoint,
            local_files_only=True,
            torch_dtype=torch.bfloat16,
            attn_implementation="sdpa",
        ).to(device)
        self.model = get_peft_model(
            base,
            LoraConfig(
                r=8,
                lora_alpha=16,
                lora_dropout=0.0,
                target_modules=["q_proj", "v_proj"],
                task_type="CAUSAL_LM",
            ),
        )
        self.params = [p for p in self.model.parameters() if p.requires_grad]
        self.opt = torch.optim.AdamW(self.params, lr=cfg.lr, weight_decay=0.0)
        self.version = 0

    def digest(self):
        h = hashlib.sha256()
        for p in self.params:
            h.update(p.detach().float().cpu().numpy().tobytes())
        return h.hexdigest()

    @torch.inference_mode()
    def sample(self, tok, prompts, k, limit, greedy=False):
        self.model.eval()
        batch = tok(
            prompts, padding=True, add_special_tokens=False, return_tensors="pt"
        ).to(self.device)
        cfg = GenerationConfig(
            max_new_tokens=limit,
            do_sample=not greedy,
            top_k=0 if not greedy else 50,
            temperature=1.0 if greedy else TEMPERATURE[self.cfg.name],
            num_return_sequences=k,
            eos_token_id=[tok.eos_token_id, tok.pad_token_id],
            pad_token_id=tok.pad_token_id,
            use_cache=True,
        )
        generated = self.model.generate(
            **batch, generation_config=cfg, logits_to_keep=1, use_model_defaults=False
        )
        outputs = []
        for i, seq in enumerate(generated.tolist()):
            group = i // k
            tail = seq[batch.input_ids.shape[1] :]
            status = Sample.Status.TRUNCATED
            for j, t in enumerate(tail):
                if t in cfg.eos_token_id:
                    tail = tail[: j + 1]
                    status = Sample.Status.COMPLETED
                    break
            prefix = tok.encode(prompts[group], add_special_tokens=False)
            outputs.append(
                Sample(
                    policy_name=self.cfg.name,
                    index=i,
                    group_index=group,
                    prompt=prompts[group],
                    response=tok.decode(tail, skip_special_tokens=True),
                    tokens=prefix + tail,
                    response_length=len(tail),
                    status=status,
                    metadata={"version": self.version},
                )
            )
        return outputs

    def logp(self, s):
        ids = torch.tensor([s.tokens], device=self.device)
        n = s.response_length
        logits = (
            self.model(input_ids=ids, use_cache=False, logits_to_keep=n + 1)
            .logits[0, :-1]
            .float()
        )
        return -torch.nn.functional.cross_entropy(
            logits / TEMPERATURE[self.cfg.name], ids[0, -n:], reduction="none"
        )

    def update(self, samples):
        """One on-policy GRPO step. Each response is weighted equally."""
        if any(
            s.policy_name != self.cfg.name or s.metadata["version"] != self.version
            for s in samples
        ):
            raise ValueError("Wrong policy or stale samples")
        if len({s.group_id for s in samples}) != self.cfg.global_batch_size:
            raise ValueError("Wrong policy batch size")
        _, advantages = normalize(None, samples)
        parts, _, _, sizes = build_dp_schedule(
            argparse.Namespace(
                micro_batch_size=1, use_dynamic_batch_size=False, balance_data=False
            ),
            dict(
                dp_size=1, cp_size=1, vpp_size=1, microbatch_group_size_per_vp_stage=1
            ),
            [len(s.tokens) for s in samples],
            global_batch_size=self.cfg.global_batch_size,
            group_indices=[s.group_id for s in samples],
        )
        if sizes != [self.cfg.global_batch_size] or sorted(parts[0]) != list(
            range(len(samples))
        ):
            raise ValueError("Missing examples in slime-n schedule")
        active = [i for i in parts[0] if advantages[i]]
        before = self.digest()
        if not active:
            return dict(active=0, version=self.version, changed=False, digest=before)
        self.model.train()
        self.opt.zero_grad(set_to_none=True)
        # Store the on-policy response likelihoods before the optimizer step.
        # With one gradient pass and dropout off, old and current coincide.
        returns = get_grpo_returns(
            torch.tensor(advantages, device=self.device),
            [torch.empty(s.response_length, device=self.device) for s in samples],
        )
        for i in active:
            logp = self.logp(samples[i])
            loss, _ = compute_policy_loss(logp.detach() - logp, returns[i], 0.2, 0.2)
            (loss.mean() / len(samples)).backward()
        norm = torch.nn.utils.clip_grad_norm_(self.params, 1.0, error_if_nonfinite=True)
        self.opt.step()
        self.opt.zero_grad(set_to_none=True)
        self.version += 1
        after = self.digest()
        if before == after or norm.item() == 0:
            raise RuntimeError("Nonconstant rewards but policy did not change")
        return dict(
            active=len(active),
            grad_norm=norm.item(),
            version=self.version,
            changed=True,
            digest=after,
        )


def collect(tok, rows, actors, limit, greedy, max_sequences=8):
    solver, verifier = (actors[k] for k in ROLES)
    k = 1 if greedy else solver.cfg.n_samples_per_prompt
    v = 1 if greedy else verifier.cfg.n_samples_per_prompt
    answers = []
    chunk = max_sequences // k
    if chunk < 1:
        raise ValueError("Generation batch must fit at least one question")
    for start in range(0, len(rows), chunk):
        group = solver.sample(
            tok,
            [solve_prompt(tok, r["prompt"]) for r in rows[start : start + chunk]],
            k,
            limit,
            greedy,
        )
        for s in group:
            s.group_index += start
            s.index += start * k
            s.group_id = s.index
        answers.extend(group)
    prompts = [
        check_prompt(tok, rows[a.group_index]["prompt"], a.response) for a in answers
    ]
    votes = []
    for start in range(0, len(prompts), 4):
        group = verifier.sample(tok, prompts[start : start + 4], v, 1, greedy)
        for s in group:
            s.group_index += start
            s.index += start * v
            s.group_id = s.group_index
        votes.extend(group)
    for i, a in enumerate(answers):
        row = rows[a.group_index]
        feedback(a, votes[i * v : (i + 1) * v], row["label"])
        a.metadata.update(question_id=row["id"], verifier_version=verifier.version)
    return answers, votes


def run(args):
    torch.manual_seed(args.seed)
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    root = Path(os.environ["SLIME_N_ROOT"]).resolve()
    revision = subprocess.check_output(
        ["git", "-C", root, "rev-parse", "HEAD"], text=True
    ).strip()
    if revision != SLIME_REV:
        raise RuntimeError(f"Expected slime-n {SLIME_REV}")
    devices = args.devices.split(",")
    if len(devices) != 2:
        raise ValueError("Expected one device per role")
    for device in set(devices):
        if device.startswith("cuda"):
            torch.cuda.set_per_process_memory_fraction(args.memory_fraction, device)
    cfg = policies(
        root, out, args.model.resolve(), args.batch, args.answers, args.votes, args.lr
    )
    train, test = prepare_data(
        args.data, args.seed, args.batch * args.steps, args.eval_size, out
    )
    meta = dict(
        vars(args),
        slime_revision=revision,
        model_revision=HF_REV,
        backend="slime-n in-process, transformers+peft",
        noise=0,
    )
    (out / "settings.json").write_text(json.dumps(meta, default=str, indent=2))
    tok = AutoTokenizer.from_pretrained(
        args.model, padding_side="left", local_files_only=True
    )
    actors = {
        name: Actor(cfg[name], dev) for name, dev in zip(ROLES, devices, strict=True)
    }
    before = {k: a.digest() for k, a in actors.items()}

    def record(stage, answers, updates=None):
        report = dict(stage=stage, **summary(answers), updates=updates)
        print(json.dumps(report), flush=True)
        with (out / "metrics.jsonl").open("a") as f:
            f.write(json.dumps(report) + "\n")
        with (out / "traces.jsonl").open("a") as f:
            for s in answers:
                f.write(
                    json.dumps(
                        dict(
                            stage=stage,
                            **s.metadata,
                            response=s.response,
                            response_length=s.response_length,
                            status=s.status.value,
                            reward=s.reward,
                        )
                    )
                    + "\n"
                )

    def evaluate(stage):
        answers, _ = collect(tok, test, actors, args.limit, True, args.max_sequences)
        record(stage, answers)

    print("Loaded both policies", before, flush=True)
    evaluate("initial")
    for step in range(args.steps):
        batch = train[step * args.batch : (step + 1) * args.batch]
        answers, votes = collect(
            tok, batch, actors, args.limit, False, args.max_sequences
        )
        # Both actors learn from the same rollout snapshot. Only the next
        # rollout sees newly updated weights, just as in train_multi_policy.
        updates = {
            "verifier": actors["verifier"].update(votes),
            "generator": actors["generator"].update(answers),
        }
        record(f"train_{step + 1}", answers, updates)
        for k, actor in actors.items():
            actor.model.save_pretrained(out / k, safe_serialization=True)
            if args.keep_history:
                actor.model.save_pretrained(
                    out / "history" / f"train_{step + 1}" / k, safe_serialization=True
                )
    evaluate("final")
    result = {
        k: dict(
            steps=a.version,
            initial=before[k],
            final=a.digest(),
            peak_mib=round(torch.cuda.max_memory_allocated(a.device) / 2**20),
        )
        for k, a in actors.items()
    }
    if not all(v["steps"] >= 2 and v["initial"] != v["final"] for v in result.values()):
        raise RuntimeError("Need at least two effective updates per policy")
    (out / "complete.json").write_text(json.dumps(result, indent=2))
    print("PASS", result)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--model", type=Path, default=Path("data/models/Qwen3-1.7B"))
    p.add_argument("--data", type=Path, default=Path("runs/tango/datasets"))
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--devices", default="cuda:0,cuda:1")
    p.add_argument("--memory-fraction", type=float, default=0.06)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--steps", type=int, default=4)
    p.add_argument("--batch", type=int, default=4)
    p.add_argument("--eval-size", type=int, default=8)
    p.add_argument("--answers", type=int, default=4)
    p.add_argument("--votes", type=int, default=4)
    p.add_argument("--keep-history", action="store_true")
    p.add_argument("--max-sequences", type=int, default=8)
    p.add_argument("--limit", type=int, default=768)
    p.add_argument("--lr", type=float, default=1e-4)
    run(p.parse_args())
