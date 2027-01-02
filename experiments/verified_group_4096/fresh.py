"""From-prompt evaluation of frozen step-800 models. No access to historical answers in sampling."""
import asyncio
import os
import sys
import time
from pathlib import Path

from study import PLAN, RUN, file, read, ref, sha, verify, write

HERE = Path(__file__).resolve().parent
OUT = RUN.with_name("verified-group-4096-01")
JOBS = [(s, a) for s in (42, 137) for a in ("rotate", "group8", "pair8")]
LIMIT, CONTEXT, OFFSET = 4096, 6144, 600000
STOPS = [151645, 151643]
CHUNKS = range(0, 93, 8)


def original(seed, arm):
    return ref(seed, arm) if arm == "rotate" else RUN / str(seed) / arm


def folder(seed, arm):
    return OUT / str(seed) / arm


def manifest():
    base = verify()
    assert len(file("eval-prompts.json")) == 93
    assert not set(file("eval-prompts.json")).intersection(file("train-prompts.json"))
    assert base["protocol"]["dev_seed_offset"] + 1488 <= OFFSET
    checkpoints = {}
    for s, a in JOBS:
        root = original(s, a)
        meta = read(root / "trained.json")
        expected = base["parent_sha"] if a == "rotate" else sha(PLAN)
        assert meta["plan"] == expected and len(meta["counts"]) == 800
        assert (meta["seed"], meta["arm"]) == (s, a)
        checkpoints[f"{s}/{a}"] = meta["model_sha"]
    return dict(parent=sha(PLAN), checkpoints=checkpoints, sampling=sha(Path(__file__)),
                prompts=base["frozen"]["eval-prompts.json"], temperature=0.75,
                max_new_tokens=LIMIT, context=CONTEXT, stops=STOPS, seed_offset=OFFSET,
                draws=16, questions=93, initialization="prompt only",
                primary="Strict ten tests, all 4096 draws vs same draw capped at 2048. Paired by question across seeds.",
                secondary="Compare historical 2048 rates and original truncated slots separately.")


def check(job, i, data, qs):
    seed, arm = job
    assert data["plan"] == sha(OUT / "plan.json")
    assert (seed, arm, i) == (data["seed"], data["arm"], data["start"])
    rows = data["rows"]
    assert len(rows) == 16 * len(qs)
    for j, row in enumerate(rows):
        assert (row["id"], row["slot"], row["seed"]) == (
            qs[j // 16]["id"], j % 16, seed * 1000000 + OFFSET + 16 * i + j)
        t = row["tokens"]
        assert 0 < len(t) <= LIMIT and not set(STOPS).intersection(t[:-1])
        assert row["stopped"] == (t[-1] in STOPS)
        assert row["stopped"] or len(t) == LIMIT
        assert isinstance(row["response"], str)
    return rows


async def collect(engine, tok, processor, seed, i, qs):
    from rollout import prompt

    async def one(q, ids, index, slot):
        rng = seed * 1000000 + OFFSET + 16 * i + index
        # Same exponential race as training. Engine argmax acts on the sampled scores.
        params = dict(temperature=0.0, top_k=-1, top_p=1.0, max_new_tokens=LIMIT,
                      custom_params={"seed": rng}, stop_token_ids=STOPS, stop=None,
                      skip_special_tokens=True, no_stop_trim=True, spaces_between_special_tokens=False)
        result = await engine.async_generate(input_ids=ids, sampling_params=params,
                                             custom_logit_processor=processor)
        tail = result["output_ids"]
        assert result["meta_info"]["prompt_tokens"] == len(ids)
        return dict(id=q["id"], slot=slot, seed=rng, tokens=tail, prompt_len=len(ids),
                    stopped=tail[-1] in STOPS, response=tok.decode(tail, skip_special_tokens=True))

    requests = []
    for q in qs:
        assert q["examples"] == []
        ids = prompt(tok, q)
        assert 0 < len(ids) <= CONTEXT - LIMIT
        for slot in range(16):
            requests.append(one(q, ids, len(requests), slot))
    return await asyncio.gather(*requests)


def generate(seed, arm):
    assert __debug__ and (seed, arm) in JOBS and os.environ["REPLAY_GPU_RUN"]
    plan = manifest()
    assert plan == read(OUT / "plan.json")
    root = folder(seed, arm)
    path = original(seed, arm) / "model.pt"
    assert sha(path) == plan["checkpoints"][f"{seed}/{arm}"]
    import torch
    import torch.distributed as dist
    import sglang
    from seeded_sampling import ExponentialRace
    from transformers import AutoTokenizer, AutoModelForCausalLM

    gpu = int(os.environ["CUDA_VISIBLE_DEVICES"])
    assert torch.cuda.device_count() == 1
    torch.cuda.set_device(0)
    torch.manual_seed(seed)
    dist.init_process_group("nccl", init_method=f"file:///dev/shm/rsi_partial/dev4096-{os.getpid()}",
                            rank=0, world_size=1)
    model = os.environ["MODEL"]
    tok = AutoTokenizer.from_pretrained(model)
    assert [tok.eos_token_id, tok.pad_token_id] == STOPS
    processor = ExponentialRace.to_str()
    engine = sglang.Engine(
        model_path=model, nccl_port=32900 + gpu, base_gpu_id=0, dtype="bfloat16",
        context_length=CONTEXT, max_total_tokens=128 * CONTEXT, mem_fraction_static=0.36,
        max_running_requests=128, cuda_graph_bs=[1, 2, 4, 8, 16, 24, 32],
        attention_backend="triton", sampling_backend="pytorch", skip_tokenizer_init=True,
        enable_custom_logit_processor=True, random_seed=seed, log_level="warning", watchdog_timeout=900)
    try:
        net = AutoModelForCausalLM.from_pretrained(model, dtype=torch.bfloat16,
                 attn_implementation="flash_attention_2", device_map={"":0}).eval()
        state = torch.load(path, map_location="cpu", mmap=True, weights_only=True)
        net.load_state_dict(state, strict=True)
        assert net.lm_head.weight is net.model.embed_tokens.weight
        assert sum(p.numel() for p in net.parameters()) == 1720574976
        assert all(torch.equal(p.detach().cpu(), state[k]) for k, p in net.named_parameters())
        del state
        torch.cuda.synchronize()
        ok, msg = engine.update_weights_from_tensor(
            [(k, v.detach()) for k, v in net.named_parameters()], flush_cache=True)
        if not ok:
            raise RuntimeError(msg)
        print(time.ctime(), "READY", seed, arm, gpu, flush=True)
        prompts = list(file("eval-prompts.json").values())
        for i in CHUNKS:
            qs = prompts[i:i + 8]
            dest = root / f"dev-{i}.json"
            if not dest.exists():
                start = time.monotonic()
                rows = engine.loop.run_until_complete(collect(engine, tok, processor, seed, i, qs))
                data = dict(plan=sha(OUT / "plan.json"), seed=seed, arm=arm, start=i, rows=rows,
                            seconds=time.monotonic()-start, gpu=gpu)
                check((seed, arm), i, data, qs)
                write(dest, data)
            rows = check((seed, arm), i, read(dest), qs)
            print(time.ctime(), "GENERATED", i+len(qs), "questions", len(rows),
                  "draws, over 2048", sum(len(r["tokens"]) > 2048 for r in rows), flush=True)
        write(root / "generated.json", dict(plan=sha(OUT/"plan.json"), seed=seed, arm=arm))
    finally:
        engine.shutdown()
        dist.destroy_process_group()


def score(seed, arm):
    from experiments.hidden_confirm.online import service, strip
    assert manifest() == read(OUT / "plan.json")
    root = folder(seed, arm)
    prompts = list(file("eval-prompts.json").values())
    with service("dev") as judge:
        for i in CHUNKS:
            path = root / f"dev-{i}.json"
            if not path.exists():
                break
            rows = check((seed, arm), i, read(path), prompts[i:i+8])
            dest = root / f"strict-{i}.json"
            if not dest.exists():
                masks = judge(strip(rows))
                assert len(masks) == len(rows)
                assert all(len(m)==10 and set(m)<=set("01ETI") and
                           (r["stopped"] or m=="I"*10) for r,m in zip(rows,masks,strict=True))
                write(dest,dict(masks=masks, batch_sha=sha(path)))
                print(time.ctime(), "SCORED", i+len(rows)//16, "questions", flush=True)


if __name__ == "__main__":
    fn = {"generate": generate, "score": score}[sys.argv[1]]
    fn(int(sys.argv[2]), sys.argv[3])
