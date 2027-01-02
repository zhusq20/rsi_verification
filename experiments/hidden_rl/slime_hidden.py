"""One Slime rollout worker and one SGLang engine per data-parallel rank."""

import asyncio
import os
import time
from argparse import Namespace

import torch
import torch.nn.functional as F
from hidden_data import SEED
from rollout import prompt
from slime.rollout.sglang_rollout import GenerateState, generate_and_rm_group
from slime.utils.ppo_utils import compute_policy_loss, get_grpo_returns
from slime.utils.types import Sample
from train_hidden import pay
from transformers import AutoModelForCausalLM


def policy_loss(logits, targets, advantage):
    # Exactly one on-policy update. Freeze the old log probabilities at this
    # forward pass so the ratio is 1 and the gradient is the score function.
    logp = -F.cross_entropy(logits.float() / 0.75, targets, reduction="none")
    (adv,) = get_grpo_returns(logp.new_tensor([advantage]), [logp])
    losses, _ = compute_policy_loss(logp.detach() - logp, adv, 0.2, 0.2)
    return losses.mean()


async def generate(args, sample, sampling_params):
    """Slime custom generation hook. Use the local engine, retaining stop IDs."""
    sampling_params.update(
        custom_params={"seed": sample.metadata["seed"]}, temperature=0.0
    )
    output = await args.engine.async_generate(
        input_ids=sample.tokens,
        sampling_params=sampling_params,
        custom_logit_processor=args.processor,
    )
    args.last_generation = time.monotonic()
    tail = output["output_ids"]
    assert 0 < len(tail) <= 2048
    sample.update_from_meta_info(args, output["meta_info"])
    assert sample.status in (Sample.Status.COMPLETED, Sample.Status.TRUNCATED)
    stops = args.rollout_stop_token_ids
    assert not set(stops).intersection(tail[:-1])
    assert tail[-1] in stops or len(tail) == 2048
    sample.tokens = sample.tokens + tail
    sample.response_length = len(tail)
    sample.response = GenerateState(args).tokenizer.decode(
        tail, skip_special_tokens=True
    )
    return sample


async def reward(args, group):
    """Keep the four answers together and serialize access to the judge pipe."""
    q = args.questions[group[0].group_index]
    rows = []
    for i, sample in enumerate(group):
        tail = sample.tokens[-sample.response_length :]
        rows.append(
            dict(
                id=q["id"],
                slot=i,
                seed=sample.metadata["seed"],
                tokens=tail,
                stopped=tail[-1] in args.rollout_stop_token_ids,
                response=sample.response,
            )
        )
    async with args.lock:
        await asyncio.to_thread(pay, [q], rows, args.step, args.worker)
    for sample, row in zip(group, rows, strict=True):
        sample.train_metadata = row
    return [r["reward"] for r in rows]


class SlimePolicy:
    def __init__(self, rank, width, *, nccl_port=None, seed=SEED):
        import sglang
        from seeded_sampling import ExponentialRace

        model = os.environ["MODEL"]
        size = width * 4
        # The spawned TP=1 scheduler must use its own rendezvous, independent
        # of the torchrun process group. All ranks see the same CUDA ordering.
        os.environ.pop("TORCHELASTIC_USE_AGENT_STORE", None)
        self.engine = sglang.Engine(
            model_path=model,
            nccl_port=nccl_port,
            base_gpu_id=rank,
            dtype="bfloat16",
            context_length=4096,
            max_total_tokens=size * 4096,
            mem_fraction_static=0.26,
            max_running_requests=size,
            cuda_graph_bs=[n for n in (1, 2, 4, 8, 16, 24, 32) if n <= size],
            attention_backend="triton",
            sampling_backend="pytorch",
            skip_tokenizer_init=True,
            enable_custom_logit_processor=True,
            random_seed=seed,
            log_level="warning",
            watchdog_timeout=900,
        )
        self.args = Namespace(
            hf_checkpoint=model,
            sglang_server_concurrency=size,
            rollout_num_gpus=1,
            rollout_num_gpus_per_engine=1,
            rollout_temperature=0.75,
            rollout_top_p=1.0,
            rollout_top_k=-1,
            rollout_max_response_len=2048,
            rollout_stop=None,
            rollout_stop_token_ids=[151645, 151643],
            rollout_skip_special_tokens=True,
            n_samples_per_prompt=4,
            partial_rollout=False,
            group_rm=True,
            sglang_speculative_algorithm=None,
            engine=self.engine,
            processor=ExponentialRace.to_str(),
            custom_generate_function_path="slime_hidden.generate",
            custom_rm_path="slime_hidden.reward",
        )
        self.tok = GenerateState(self.args).tokenizer
        assert [
            self.tok.eos_token_id,
            self.tok.pad_token_id,
        ] == self.args.rollout_stop_token_ids
        self.model = AutoModelForCausalLM.from_pretrained(
            model,
            dtype=torch.bfloat16,
            attn_implementation="flash_attention_2",
            device_map={"": rank},
        ).eval()
        self.n = sum(p.numel() for p in self.model.parameters())
        assert self.n == 1720574976 and all(
            p.requires_grad for p in self.model.parameters()
        )
        assert self.model.lm_head.weight is self.model.model.embed_tokens.weight

    def sync(self):
        torch.cuda.synchronize()
        ok, msg = self.engine.update_weights_from_tensor(
            [(name, p.detach()) for name, p in self.model.named_parameters()],
            flush_cache=True,
        )
        if not ok:
            raise RuntimeError(msg)

    async def collect(self, qs, step, offset, worker):
        args = self.args
        args.questions, args.step, args.worker, args.lock = (
            qs,
            step,
            worker,
            asyncio.Lock(),
        )
        state = GenerateState(args)
        jobs = []
        for i, q in enumerate(qs):
            ids = prompt(self.tok, q)
            assert len(ids) + 2048 <= 4096
            group = []
            for slot in range(4):
                index = 4 * (offset + i) + slot
                seed = SEED * 1000000 + step * 128 + index
                group.append(
                    Sample(
                        group_index=i, index=index, tokens=ids, metadata=dict(seed=seed)
                    )
                )
            jobs.append(
                generate_and_rm_group(args, group, state.sampling_params.copy())
            )
        groups = await asyncio.gather(*jobs)
        rows = [s.train_metadata for g in groups for s in g]
        assert [s.reward for g in groups for s in g] == [r["reward"] for r in rows]
        return rows

    def rollout(self, qs, step, offset, worker):
        start = time.monotonic()
        rows = self.engine.loop.run_until_complete(
            self.collect(qs, step, offset, worker)
        )
        return rows, self.args.last_generation - start
