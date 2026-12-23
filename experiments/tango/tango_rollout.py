"""slime-n --custom-generate-function-path tango_rollout.generate."""

import asyncio
from copy import copy
from functools import lru_cache

from transformers import AutoTokenizer
from slime.utils.types import Sample

from core import TEMPERATURE, check_prompt, solve_prompt, feedback, ROLES


@lru_cache(maxsize=2)
def tokenizer(path):
    return AutoTokenizer.from_pretrained(path, local_files_only=True)


async def generate(args, sample, sampling_params, evaluation=False):
    from examples.multi_policy_generator_verifier.agent_system import generate_response

    if not set(ROLES).issubset(getattr(args, "sglang_model_routers", {}) or {}):
        raise RuntimeError("Both named SGLang routers must be present")
    tok = tokenizer(args.hf_checkpoint)
    ctx = copy(args)
    ctx.tokenizer = tok
    ctx.results_dict = {role: [] for role in ROLES}
    ctx.sample = sample

    async def draw(role, prompt, limit, offset):
        request = copy(ctx)
        params = dict(sampling_params)
        params.update(
            temperature=0.0 if evaluation else TEMPERATURE[role],
            max_new_tokens=limit,
            top_k=-1,
            top_p=1.0,
        )
        if params.get("sampling_seed") is not None:
            params["sampling_seed"] += offset
        request.sampling_params = params
        result = await generate_response(request, prompt, key=role)
        if (
            result is None
            or result.status not in (Sample.Status.COMPLETED, Sample.Status.TRUNCATED)
            or not result.response_length
        ):
            raise RuntimeError(f"Invalid {role} generation, refusing a partial group")
        result.group_id = sample.index
        return result

    # Each upstream clone owns exactly one answer and a group of verdicts.
    # Slime-n schedules group_id units, but normalizes GRPO by group_index.
    question = sample.prompt
    if not isinstance(question, str):
        raise TypeError("Expected raw text prompt without --apply-chat-template")
    answer = await draw(
        "generator", solve_prompt(tok, question), sampling_params["max_new_tokens"], 0
    )
    answer.group_index = sample.group_index
    prompt = check_prompt(tok, question, answer.response)
    count = 1 if evaluation else args.n_samples_per_prompt
    votes = await asyncio.gather(
        *(draw("verifier", prompt, 1, i + 1) for i in range(count))
    )
    for v in votes:
        v.group_index = sample.index
    feedback(answer, votes, sample.label)
    return [answer, *votes]
