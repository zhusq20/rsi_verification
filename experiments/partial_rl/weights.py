"""Lossless BF16 deltas from the frozen release. The tied embedding is stored once."""

from pathlib import Path
import hashlib
import os
import numpy as np
import torch
import zstandard
from safetensors import safe_open
from design import OUT, WORK, save, read, digest


def path(arm, step):
    return WORK / OUT.name / arm / f"model-{step}.pt"


def reference():
    folder = Path(os.environ["MODEL"])
    for p in sorted(folder.glob("model-*.safetensors")):
        with safe_open(p, framework="pt", device="cpu") as f:
            for k in f.keys():
                if k != "lm_head.weight":
                    yield k, f.get_tensor(k).view(torch.int16).numpy()


def pack(model, arm, step):
    file = path(arm, step)
    tmp = file.with_suffix(".partial")
    torch.save(model.state_dict(), tmp)
    tmp.replace(file)
    root = OUT / arm
    zfile = root / f"model-{step}.zst"
    local = file.with_suffix(".zst")
    raw = torch.load(file, map_location="cpu", mmap=True, weights_only=True)
    assert torch.equal(raw["lm_head.weight"], raw["model.embed_tokens.weight"])
    h = hashlib.sha256()
    comp = zstandard.ZstdCompressor(level=3)
    with local.open("wb") as dest:
        names = []
        for k, b in reference():
            a = raw[k].view(torch.int16).numpy()
            assert a.shape == b.shape and raw[k].dtype == torch.bfloat16
            names.append(k)
            for j in range(0, len(b), 4096):
                arr = a[j : j + 4096]
                h.update(arr)
                delta = arr - b[j : j + 4096]
                dest.write(comp.compress(delta.view("u1").reshape(-1, 2).T.copy()))
        assert set(names) == set(raw) - {"lm_head.weight"}
    import shutil

    partial = zfile.with_suffix(".part")
    shutil.copyfile(local, partial)
    assert digest(local) == digest(partial)
    partial.replace(zfile)
    meta = dict(
        step=step,
        arm=arm,
        sha=digest(file),
        packed=digest(local),
        size=local.stat().st_size,
        raw=h.hexdigest(),
        names=names,
    )
    save(root / f"model-{step}.json", meta)
    local.unlink()


def restore(arm, step, check_only=False, *, source=OUT):
    root = source / arm
    meta = read(root / f"model-{step}.json")
    zfile = root / f"model-{step}.zst"
    assert meta["packed"] == digest(zfile)
    state = {}
    h = hashlib.sha256()
    names = []
    with (
        zfile.open("rb") as f,
        zstandard.ZstdDecompressor().stream_reader(f, read_across_frames=True) as inp,
    ):
        for k, b in reference():
            names.append(k)
            t = torch.empty(b.shape, dtype=torch.bfloat16)
            for j in range(0, len(b), 4096):
                v = b[j : j + 4096]
                x = inp.read(v.nbytes)
                assert len(x) == v.nbytes
                delta = (
                    np.frombuffer(x, dtype="u1")
                    .reshape(2, -1)
                    .T.copy()
                    .view("i2")
                    .reshape(v.shape)
                )
                a = delta + v
                h.update(a)
                t[j : j + 4096].view(torch.int16).numpy()[:] = a
            if not check_only:
                state[k] = t
        assert not inp.read(1)
    assert h.hexdigest() == meta["raw"] and names == meta["names"]
    if not check_only:
        state["lm_head.weight"] = state["model.embed_tokens.weight"]
    return state


def load_state(arm, step):
    file = path(arm, step)
    if file.exists() and digest(file) == read(OUT / arm / f"model-{step}.json")["sha"]:
        return torch.load(file, map_location="cpu", mmap=True, weights_only=True)
    return restore(arm, step)
