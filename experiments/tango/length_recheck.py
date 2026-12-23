"""Isolated evaluation of immutable adapters. Yield immediately to the next judge batch."""

import fcntl
import os
import json
from pathlib import Path
import sys
import time

from fixed_design import ARMS, MODEL, design, read, lines, save, sampling_seed
from fixed_solver import Solver
from core import solve_prompt, last_box, grade
from check import digest
from transformers import AutoModelForCausalLM
from peft import PeftModel
import torch
from vllm import LLM, SamplingParams


ROOT = Path("runs/tango/fixed-judge-eurus-02/seed-42")
LIMIT = 4096
PLACEMENT = ROOT.parent / "math500-4096" / "inline.json"


class JudgeIdle:
    """Observe the trainer's atomic files, with no calls to its processes."""

    def __init__(self, gpu, last_step):
        self.gpu = gpu
        cfg = json.loads(PLACEMENT.read_text())
        self.servers = cfg["physical_judge_endpoints"]
        self.local = [a for a in ARMS if cfg["solvers"][a] == gpu]
        assert len(self.local) == 1 and gpu in cfg["backfill_devices"]
        self.last_step = last_step
        self.step = max(
            int(p.name) for p in (ROOT / "monitor").iterdir() if p.name.isdigit()
        )
        self.ready = False
        self.deadline = 0
        self.expected = None

    def wait(self, startup=False):
        if self.ready and time.monotonic() < self.deadline:
            return
        while self.step <= self.last_step:
            mon = ROOT / "monitor" / str(self.step)
            if (mon / "done.json").is_file():
                self.step += 1
                self.expected = None
                continue
            free = False
            if not (mon / "blind.jsonl").exists():
                # The local arm has finished, and the remaining arms are still sampling.
                local = ROOT / self.local[0] / f"answers-{self.step}.jsonl"
                free = local.is_file() and not all(
                    (ROOT / a / f"answers-{self.step}.jsonl").is_file() for a in ARMS
                )
                if free and startup:
                    free = time.time() - local.stat().st_mtime < 3
            elif (mon / "calls.jsonl").is_file() and not startup:
                if self.expected is None:
                    keys = sorted(r["key"] for r in read(mon / "blind.jsonl"))
                    self.total = len(keys)
                    self.expected = set(
                        keys[(self.gpu - self.step) % self.servers :: self.servers]
                    )
                # Both logical shards on this physical endpoint must be done.
                logs = (mon / "calls.jsonl").read_text().split("\n")[:-1]
                completed = {
                    r["key"] for r in map(json.loads, logs) if r["endpoint"] == self.gpu
                }
                free = (
                    bool(completed)
                    and self.expected == completed
                    and len(logs) < self.total
                )
            if free != self.ready:
                print(time.time(), "RESUME" if free else "YIELD", self.step, flush=True)
                self.ready = free
            if free:
                self.deadline = time.monotonic() + 0.20
                return
            time.sleep(0.8)


class Evaluation(Solver):
    def __init__(self, plan, gate):
        self.plan = plan
        self.gate = gate
        self.device = "cuda:0"
        base = AutoModelForCausalLM.from_pretrained(
            MODEL,
            local_files_only=True,
            torch_dtype=torch.bfloat16,
            attn_implementation="sdpa",
        )
        print("Waiting for idle judge", gate.gpu, gate.step, flush=True)
        gate.wait(startup=True)
        self.llm = LLM(
            str(MODEL.resolve()),
            gpu_memory_utilization=0.145,
            max_model_len=6144,
            max_num_seqs=160,
            enable_prefix_caching=False,
            dtype="bfloat16",
            disable_log_stats=True,
            generation_config="vllm",
            seed=plan["seed"],
        )
        engine = self.llm.llm_engine
        self.runner = engine.model_executor.driver_worker.worker.model_runner.model
        self.tok = self.llm.get_tokenizer()
        self.loaded = None
        gate.wait()
        self.base = base.to(self.device)
        step = engine.step

        def yield_to_judge():
            gate.wait()
            return step()

        engine.step = yield_to_judge

    def load_adapter(self, arm, t):
        p = ROOT / arm / f"ckpt-{t}" if t else ROOT / self.plan["adapter"]
        saved = (
            json.loads((p / "update.json").read_text())
            if t
            else dict(version=0, digest=self.plan["initial"])
        )
        assert saved["version"] == t and saved["digest"] == digest(p)
        self.gate.wait()
        if self.loaded is not None:
            self.base = self.model.unload()
            if hasattr(self.base, "peft_config"):
                del self.base.peft_config
        self.model = PeftModel.from_pretrained(
            self.base, str(p), is_trainable=True
        ).eval()
        self.params = [p for p in self.model.parameters() if p.requires_grad]
        assert self.digest() == saved["digest"]
        self.gate.wait()
        self.sync()
        print("LOADED", arm, t, self.loaded, flush=True)


def claim(outdir, items, cfg):
    """Workers share one queue. A failed process releases its advisory lock."""
    for item in items:
        arm, step = item.split("-")
        t = int(step)
        assert arm in ARMS and t in cfg["eval_steps"] and (t or arm == "baseline")
        out = outdir / item
        if (out / "results.jsonl").exists():
            continue
        out.mkdir(exist_ok=True)
        with (out / "worker.lock").open("a") as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                continue
            if not (out / "results.jsonl").exists():
                yield item, arm, t, out


def main():
    outdir = Path(sys.argv[1])
    gpu = int(os.environ["CUDA_VISIBLE_DEVICES"])
    if (
        gpu not in (0, 1, 2)
        or gpu not in json.loads(PLACEMENT.read_text())["backfill_devices"]
    ):
        raise RuntimeError("Outside the approved backfill allocation")
    if ROOT.resolve() in (outdir.resolve(), *outdir.resolve().parents):
        raise ValueError("Use an independent output directory")
    assert all(
        int(c.split("-")[1]) < json.loads(PLACEMENT.read_text())["first_step"]
        for c in sys.argv[2:]
    )
    cfg = design(ROOT)
    test = read(ROOT / "eval.jsonl")
    assert len(test) == 500 and cfg["eval_limit"] == 1536
    policy = Evaluation(cfg, JudgeIdle(gpu, cfg["steps"]))
    prompts = [solve_prompt(policy.tok, q["prompt"]) for q in test]
    max_input = max(
        len(policy.tok.encode(p, add_special_tokens=False)) for p in prompts
    )
    assert max_input + LIMIT <= 6144
    for item, arm, t, out in claim(outdir, sys.argv[2:], cfg):
        policy.load_adapter(arm, t)
        seed = sampling_seed(cfg, t)
        params = [
            SamplingParams(
                n=1,
                temperature=0.0,
                seed=seed + j,
                top_k=-1,
                top_p=1.0,
                max_tokens=LIMIT,
                stop_token_ids=[policy.tok.eos_token_id, policy.tok.pad_token_id],
            )
            for j in range(len(test))
        ]
        print("GENERATE", item, time.time(), flush=True)
        requests = policy.llm.generate(prompts, params, use_tqdm=False)
        rows = []
        for j, (req, q) in enumerate(zip(requests, test, strict=True)):
            ans = req.outputs[0]
            tail = list(ans.token_ids)
            assert 0 < len(tail) <= LIMIT and ans.finish_reason in ("stop", "length")
            assert ans.finish_reason != "length" or len(tail) == LIMIT
            text = policy.tok.decode(tail, skip_special_tokens=True)
            rows.append(
                dict(
                    id=q["id"],
                    slot=j,
                    seed=seed + j,
                    version=t,
                    status=ans.finish_reason,
                    length=len(tail),
                    final=last_box(text),
                    response=text,
                    tokens=tail,
                )
            )
        lines(out / "outputs.jsonl", rows)
        save(
            out / "metadata.json",
            dict(
                step=t,
                arm=arm,
                adapter=policy.loaded,
                questions=len(test),
                max_tokens=LIMIT,
                max_input=max_input,
                context=6144,
                temperature=0.0,
                device=gpu,
            ),
        )
        print("GENERATED", item, time.time(), flush=True)
        for q, r in zip(test, rows, strict=True):
            r.pop("tokens")
            r["correct"] = bool(
                r["status"] == "stop" and grade(q["label"], r["response"])
            )
        lines(out / "results.jsonl", rows)
        print(
            "EVALUATED",
            item,
            sum(r["correct"] for r in rows),
            sum(r["status"] == "length" for r in rows),
            time.time(),
            flush=True,
        )


if __name__ == "__main__":
    main()
