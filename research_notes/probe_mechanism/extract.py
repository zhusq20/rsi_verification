"""Offline teacher forcing on stored answers. Right padding never precedes a readout."""

import os
import time
import json
import hashlib
import fcntl
import subprocess
from pathlib import Path
import numpy as np
import torch
import transformers
from transformers import AutoTokenizer, AutoModelForCausalLM
from corpus import OUT, HERE, STATES, SEEDS, load, folder, signature, questions, digest

MODEL = Path(os.getenv("PROBE_MODEL", "/tmp/rsi_partial/model"))
INSTRUCTION = "Write a complete Python 3 program using standard input and output. Return only the code in one python code block.\n\n"


def lock_gpu():
    gpu = int(os.environ["CUDA_VISIBLE_DEVICES"])
    path = Path("/dev/shm/rsi_partial") / f"replay-gpu-{gpu}.lock"
    path.parent.mkdir(exist_ok=True, parents=True)
    lock = path.open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    used = int(
        subprocess.check_output(
            [
                "nvidia-smi",
                "-i",
                str(gpu),
                "--query-gpu=memory.used",
                "--format=csv,noheader,nounits",
            ]
        )
    )
    assert used < 256, used
    return lock


@torch.inference_mode()
def encode(model, batch):
    width = max(len(x) + len(y) for x, y in batch)
    ids = torch.tensor(
        [x + y + [0] * (width - len(x) - len(y)) for x, y in batch], device="cuda"
    )
    # Causal attention means the padded suffix cannot affect earlier tokens.
    lengths = torch.tensor([len(y) for _, y in batch], device="cuda")
    start = torch.tensor([len(x) for x, _ in batch], device="cuda")
    pos = torch.arange(width, device="cuda")
    mask = (pos >= start[:, None]) & (pos < (start + lengths)[:, None])
    z = []

    def capture(layer, inputs, out):
        h = out[0] if isinstance(out, tuple) else out
        z.append(
            (h * mask.unsqueeze(-1)).sum(1, dtype=torch.float32) / lengths[:, None]
        )

    hook = model.model.layers[13].register_forward_hook(capture)
    try:
        h = model.model(ids, use_cache=False).last_hidden_state
    finally:
        hook.remove()
    # Predict each answer token from its prefix, excluding the stop token.
    i, j = torch.where(mask)
    nll = []
    for a, b in zip(i.split(2048), j.split(2048)):
        logits = model.lm_head(h[a, b - 1])
        nll.append(
            torch.nn.functional.cross_entropy(
                logits.float(), ids[a, b], reduction="none"
            )
        )
    lp = -torch.stack(
        [u.mean() for u in torch.cat(nll).split([len(y) for _, y in batch])]
    )
    return z[0].cpu().numpy(), lp.cpu().numpy()


def main():
    lock = lock_gpu()
    OUT.mkdir(exist_ok=True, parents=True)
    tok = AutoTokenizer.from_pretrained(MODEL, local_files_only=True)
    prompts = {
        q: tok.apply_chat_template(
            [dict(role="user", content=INSTRUCTION + p)],
            add_generation_prompt=True,
            enable_thinking=False,
        )
        for q, (_, p) in questions().items()
    }
    plan = digest((HERE / "PLAN_zh.md").read_bytes())
    model = None
    prev_state = None
    for state in STATES:
        for seed in SEEDS:
            file = OUT / f"{state}-{seed}.npz"
            rows = load(seed, state)
            sig = signature(rows)
            if file.exists():
                with np.load(file) as prev:
                    assert prev["signature"] == sig and prev["plan"] == plan
                continue
            t = time.monotonic()
            print("start", state, seed, len(rows))
            if model is None or (
                state in ("base", "base_on_stay")
                and prev_state not in ("base", "base_on_stay")
            ):
                model = (
                    AutoModelForCausalLM.from_pretrained(
                        MODEL,
                        dtype=torch.bfloat16,
                        local_files_only=True,
                        attn_implementation="sdpa",
                    )
                    .eval()
                    .cuda()
                )
                assert len(model.model.layers) == 28
            if state not in ("base", "base_on_stay"):
                w = folder(seed, state) / "model.pt"
                weights = torch.load(
                    w, weights_only=True, map_location="cpu", mmap=True
                )
                model.load_state_dict(weights, strict=True)
                del weights
                with w.open("rb") as stream:
                    sha = hashlib.file_digest(stream, "sha256").hexdigest()
            else:
                sha = "base"
            prev_state = state
            keys = [(r["id"], r["response"]) for r in rows]
            idx = {k: i for i, k in enumerate(dict.fromkeys(keys))}
            answers = tok([s for _, s in idx], add_special_tokens=False)["input_ids"]
            assert all(answers)
            seq = [(prompts[q], y) for (q, _), y in zip(idx, answers)]
            order = sorted(range(len(seq)), key=lambda k: sum(map(len, seq[k])))
            z = np.empty((len(seq), 2048), np.float32)
            lp = np.empty(len(seq), np.float32)
            a = 0
            while a < len(order):
                b = a + 1
                while (
                    b < len(order)
                    and (b + 1 - a) * sum(map(len, seq[order[b]])) <= 24576
                ):
                    b += 1
                ix = order[a:b]
                z[ix], lp[ix] = encode(model, [seq[k] for k in ix])
                if a == 0:
                    single, score = encode(model, [seq[ix[0]]])
                    cosine = float(
                        np.dot(single[0], z[ix[0]])
                        / (np.linalg.norm(single) * np.linalg.norm(z[ix[0]]))
                    )
                    print("batch check", cosine, score[0], lp[ix[0]], len(seq))
                    assert cosine > 0.999 and abs(score[0] - lp[ix[0]]) < 0.05
                a = b
            assert np.isfinite(z).all() and np.isfinite(lp).all()
            ix = [idx[k] for k in keys]
            lengths = np.array([len(answers[k]) for k in ix])
            meta = dict(
                plan=plan,
                signature=sig,
                sha=sha,
                state=state,
                seed=seed,
                seconds=time.monotonic() - t,
                torch_version=str(torch.__version__),
                transformers_version=transformers.__version__,
                unique=len(seq),
                n=len(rows),
                token_mismatch=int(
                    sum(
                        n != r["length"] - int(r["stopped"])
                        for n, r in zip(lengths, rows)
                    )
                ),
                cosine=cosine,
            )
            print(json.dumps(meta))
            with file.with_suffix(".tmp").open("wb") as f:
                np.savez(f, z=z[ix], lp=lp[ix], lengths=lengths, **meta)
            file.with_suffix(".tmp").replace(file)
    lock.close()


if __name__ == "__main__":
    main()
