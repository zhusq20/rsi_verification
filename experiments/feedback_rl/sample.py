"""Sample without running a judge, using the existing seeded SGLang sampler."""

import asyncio

from rollout import prompt
from slime_hidden import GenerateState, Sample, generate


async def collect(policy, qs, count, start):
    args = policy.args
    state = GenerateState(args)

    async def one(q, ids, index, slot):
        seed = start + index
        sample = Sample(
            group_index=index // count, index=index, tokens=ids, metadata={"seed": seed}
        )
        async with state.semaphore:
            s = await generate(args, sample, state.sampling_params.copy())
        tail = s.tokens[-s.response_length :]
        return dict(
            id=q["id"],
            slot=slot,
            seed=seed,
            tokens=tail,
            response=s.response,
            stopped=tail[-1] in args.rollout_stop_token_ids,
        )

    jobs = []
    for q in qs:
        ids = prompt(policy.tok, q)
        assert len(ids) + 2048 <= 4096
        for slot in range(count):
            jobs.append(one(q, ids, len(jobs), slot))
    return await asyncio.gather(*jobs)


def sample(policy, qs, count, start):
    return policy.engine.loop.run_until_complete(collect(policy, qs, count, start))
