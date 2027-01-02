from design_rx import (
    OUT,
    PLAN,
    HERE,
    BASE,
    MODELS,
    START,
    ARMS,
    CHECKS,
    identity,
    source,
)
from selection import STOPS, sha, read, save, jsonl, records

EPLAN = OUT / "evaluation-plan.json"
EV = OUT / "eval"


def job(name):
    mode, arm = name.split("_")
    assert mode in ("p0", "p1", "draw")
    if mode == "p0":
        assert arm in MODELS
    if mode == "draw":
        assert arm.split("@")[0] in ARMS and ("@" not in arm or arm.endswith("@20"))
    if mode == "p1":
        assert "@" in arm
    folder = EV / name
    return mode, arm, folder


def inputs(name, answers=False):
    mode, arm, folder = job(name)
    p = read(EPLAN)
    assert p["training"] == sha(PLAN)
    f = (
        ("p1" if mode == "draw" else mode)
        + ("-questions" if answers else "-prompts")
        + ".jsonl"
    )
    assert sha(OUT / f) == p["files"][f]
    rows = records(OUT / f)
    if not answers:
        assert all(
            set(q) == {"id", "prompt", "examples"} and not q["examples"] for q in rows
        )
    return rows


def start(name, script):
    mode, arm, folder = job(name)
    folder.mkdir(exist_ok=True, parents=True)
    origin = identity(arm)
    if arm in MODELS:
        assert origin == read(PLAN)["sources"][arm]
    info = dict(
        name=name,
        origin=origin,
        plan=sha(EPLAN),
        script=sha(script),
        io=sha(HERE / "io_rx.py"),
    )
    save(folder / "identity.json", info, freeze=True)
    return arm, folder, inputs(name)


def weights(arm):
    import torch
    from weights import restore

    root, a, step = source(arm)
    if arm == "M200":
        return torch.load(START, map_location="cpu", mmap=True, weights_only=True)
    return restore(a, step, source=root)
