"""Check actual changes to common model tensors after the author's BF16 export."""

import json
import sys
from contextlib import ExitStack
from pathlib import Path

import torch
from safetensors import safe_open


def load_weights(folder, stack):
    if (folder / "model.safetensors").exists():
        f = stack.enter_context(safe_open(folder / "model.safetensors", framework="pt"))
        return {k: f for k in f.keys()}
    index = json.loads((folder / "model.safetensors.index.json").read_text())[
        "weight_map"
    ]
    files = {
        file: stack.enter_context(safe_open(folder / file, framework="pt"))
        for file in set(index.values())
    }
    return {key: files[file] for key, file in index.items()}


def compare(previous, current):
    with ExitStack() as stack:
        old, new = (load_weights(Path(p), stack) for p in (previous, current))
        # The upstream merger also writes lm_head.weight, which Qwen3-1.7B-Base ties to the embedding.
        keys = set(old) - {"lm_head.weight"}
        assert keys == set(new) - {"lm_head.weight"}
        changes = []
        for key in sorted(keys):
            a = old[key].get_tensor(key)
            b = new[key].get_tensor(key)
            assert a.shape == b.shape and a.dtype == b.dtype
            if not torch.isfinite(b).all().item():
                raise ValueError(f"Nonfinite weight in {key}")
            changes.append((a != b).count_nonzero().item())
    return {
        "tensors_compared": len(changes),
        "tensors_changed": sum(n > 0 for n in changes),
        "parameters_changed": sum(changes),
    }


if __name__ == "__main__":
    stats = compare(sys.argv[1], sys.argv[2])
    print(json.dumps(stats))
    if not stats["parameters_changed"]:
        raise SystemExit(
            "Exported weights did not change. Check the effective learning rate."
        )
