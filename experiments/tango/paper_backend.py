"""Local full-parameter GRPO with a shared vLLM rollout engine and two training devices."""

import torch
from slime.utils.ppo_utils import compute_approx_kl, compute_policy_loss
from slime.utils.types import Sample
from paper_sft import MODEL, get_model


class Policy:
    def __init__(self, name, path, device):
        self.name = name
        self.device = device
        self.net = get_model(path, device, True)
        self.ref = get_model(path, device, False)
        self.opt = torch.optim.AdamW(
            self.net.parameters(), lr=1e-6, weight_decay=0.01, fused=True
        )
        self.version = 0
        self.rollout_weights = None

    def weights(self):
        if self.rollout_weights is None:
            self.rollout_weights = {
                k: v.detach().to(torch.bfloat16).to("cuda:0")
                for k, v in self.net.named_parameters()
            }
        return self.rollout_weights

    def update(self, samples, advantages):
        assert all(
            s.policy_name == self.name and s.metadata["version"] == self.version
            for s in samples
        )
        nt = sum(s.response_length for s in samples)
        self.opt.zero_grad(set_to_none=True)
        kl_sum = 0
        ent_sum = 0
        for sample, adv in zip(samples, advantages, strict=True):
            n = sample.response_length
            assert adv.shape == (n,)
            ids = torch.tensor([sample.tokens], device=self.device)
            target = ids[0, -n:]

            def logits(net):
                return (
                    net(ids, use_cache=False, logits_to_keep=n + 1)
                    .logits[0, :-1]
                    .float()
                )

            with torch.no_grad():
                ref = -torch.nn.functional.cross_entropy(
                    logits(self.ref), target, reduction="none"
                )
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logp = logits(self.net).log_softmax(-1)
                actual = logp.gather(1, target[:, None]).squeeze(-1)
                ent = -(logp.exp() * logp).sum(-1)
                # Single on-policy update with dropout disabled.
                pg, _ = compute_policy_loss(
                    actual.detach() - actual, adv.to(self.device), 0.2, 0.2
                )
                kl = compute_approx_kl(actual, ref, "low_var_kl")
                loss = (pg + 0.001 * kl - 0.001 * ent).sum() / nt
            loss.backward()
            kl_sum += kl.detach().sum().item()
            ent_sum += ent.detach().sum().item()
            del loss, pg, ent, kl, logp, actual
        norm = torch.nn.utils.clip_grad_norm_(
            self.net.parameters(), 1.0, error_if_nonfinite=True
        )
        probe = self.net.model.layers[-1].self_attn.v_proj.weight
        before = probe.detach().clone()
        self.opt.step()
        changed = (probe.detach() != before).sum().item()
        if not changed:
            raise RuntimeError("No parameter change")
        self.opt.zero_grad(set_to_none=True)
        self.version += 1
        self.rollout_weights = None
        return dict(
            version=self.version,
            norm=norm.item(),
            changed_probe=changed,
            kl=kl_sum / nt,
            entropy=ent_sum / nt,
            nonzero_adv=sum(bool(a.any()) for a in advantages),
            tokens=nt,
        )


class Engine:
    def __init__(self):
        from vllm import LLM

        self.llm = LLM(
            str(MODEL.resolve()),
            gpu_memory_utilization=0.48,
            max_model_len=8192,
            max_num_seqs=64,
            enable_prefix_caching=False,
            dtype="bfloat16",
            disable_log_stats=True,
            generation_config="vllm",
            seed=42,
        )
        self.runner = (
            self.llm.llm_engine.model_executor.driver_worker.worker.model_runner.model
        )
        self.tok = self.llm.get_tokenizer()
        self.loaded = None

    @torch.no_grad()
    def sample(self, policy, prompts, n, greedy=False):
        from vllm import SamplingParams

        identity = (policy.name, policy.version)
        if identity != self.loaded:
            w = policy.weights()
            names = self.runner.load_weights(w.items())
            missing = set(dict(self.runner.named_parameters())) - names
            if missing:
                raise RuntimeError(str(missing)[:300])
            if not torch.equal(
                self.runner.model.layers[-1].self_attn.o_proj.weight,
                w[
                    f"model.layers.{len(self.runner.model.layers) - 1}.self_attn.o_proj.weight"
                ],
            ):
                raise RuntimeError("Rollout weights out of sync")
            self.loaded = identity
        is_solver = policy.name == "generator"
        limit = 2048 if is_solver else 4096
        args = SamplingParams(
            temperature=0 if greedy else 1.0,
            top_p=1.0,
            top_k=-1,
            n=n,
            max_tokens=limit,
            stop_token_ids=[self.tok.eos_token_id, self.tok.pad_token_id],
        )
        requests = self.llm.generate(prompts, args, use_tqdm=False)
        result = []
        for i, request in enumerate(requests):
            assert len(request.prompt_token_ids) <= (2048 if is_solver else 4096)
            assert len(request.outputs) == n
            for answer in request.outputs:
                tail = list(answer.token_ids)
                result.append(
                    Sample(
                        policy_name=policy.name,
                        index=len(result),
                        group_index=i,
                        group_id=i,
                        prompt=prompts[i],
                        tokens=list(request.prompt_token_ids) + tail,
                        response_length=len(tail),
                        response=self.tok.decode(tail, skip_special_tokens=True),
                        status=Sample.Status.COMPLETED
                        if answer.finish_reason == "stop"
                        else Sample.Status.TRUNCATED,
                        metadata={"version": policy.version},
                    )
                )
        return result
