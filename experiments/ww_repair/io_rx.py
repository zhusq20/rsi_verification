"""Fresh-panel adapter for the project's unmodified greedy_rx decoder."""

from pathlib import Path
from freeze import RUNS
from selection import STOPS, jsonl, read, records, save, sha
from panel_ww import HERE, DIR

__all__ = ["start", "weights", "STOPS", "jsonl", "sha", "records", "save"]
EV = DIR / "eval"
EPLAN = DIR / "evaluation-plan.json"
DECODER = HERE.parent / "relapse/greedy_rx.py"
SEEDS = (42, 142, 242)
ARMS = ("WW", "WS", "Skip-S", "SS", "W300")
JOBS = [
    f"{s}_{a}" for a in ("Skip-S", "SS", "WS", "W300", "WW") for s in (142, 242, 42)
]


def location(name):
    assert name in JOBS
    s, arm = name.split("_")
    n = 300 if arm == "W300" else 400
    if s == "42":
        if arm == "W300":
            return RUNS / "p0-codecontests-01", "A", n
        if arm in ("WS", "WW"):
            return RUNS / "p0-codecontests-replay-01-s42", arm[-1], n
        return RUNS / "p0-codecontests-replay-history01-s42", arm, n
    tag = "ww01" if arm == "WW" else "repair02"
    return RUNS / f"p0-codecontests-replay-{tag}-s{s}", "W" if arm == "W300" else arm, n


def identity(name):
    path, a, n = location(name)
    meta = path / a / f"model-{n}.json"
    assert read(path / a / f"verified-{n}.json") == dict(arm=a, step=n, meta=sha(meta))
    s, arm = name.split("_")
    if s != "42":
        if arm == "WW":
            assert read(HERE / f"results/training-{s}.json")["model"] == sha(meta)
            assert read(path / a / "complete.json")["plan_sha"] == sha(
                path / "plan.json"
            )
        else:
            assert (
                read(HERE.parent / f"repair_replication/results/training-{s}.json")[
                    "weights"
                ][a]
                == read(meta)["raw"]
            )
    return dict(file=str(meta.relative_to(RUNS)), meta=sha(meta), raw=read(meta)["raw"])


def prepare():
    panel = read(DIR / "panel.json")
    for k, h in panel["files"].items():
        assert sha(DIR / k) == h
    for k, h in panel["scripts"].items():
        assert sha(HERE / k) == h
    from panel_ww import variants

    qs = records(DIR / "questions.jsonl")
    roster = records(DIR / "roster.jsonl")
    assert qs == [z for r in roster for z in variants(r, r["anchor"])]
    assert records(DIR / "prompts.jsonl") == [
        dict(id=q["id"], prompt=q["prompt"], examples=[]) for q in qs
    ]
    assert len(qs) == 4 * len(roster) == panel["requests"]
    refs = {}
    for name in JOBS:
        if name in ("142_WW", "242_WW"):
            refs[name] = dict(training_plan=sha(location(name)[0] / "plan.json"))
        else:
            refs[name] = identity(name)
    scripts = [
        HERE / k for k in ("io_rx.py", "grade_ww.py", "METHOD_zh.md", "verify_ww.py")
    ]
    scripts.extend(
        [
            DECODER,
            HERE.parent / "full_rl/rollout.py",
            HERE.parent / "signal_replay/evaluate.py",
            HERE.parent / "p0_codecontests/evaluate_p0.py",
            HERE.parent / "full_rl/sandbox.py",
            HERE.parent / "full_rl/isolated.py",
            HERE.parent / "transfer/batch_judge.py",
            HERE.parent / "history_repair/check_behavior.py",
            HERE.parent / "history_repair/compare_history.py",
            HERE.parent / "p0_codecontests/behavior.py",
            HERE.parent / "hidden_rl/paid_worker.py",
        ]
    )
    plan = dict(
        panel=sha(DIR / "panel.json"),
        jobs=refs,
        requests=panel["requests"],
        scripts={str(k.relative_to(HERE.parents[1])): sha(k) for k in scripts},
        decoding="greedy, 4096 incl stop, prompt <=2048, slot refill every 64, single and double on same tasks",
        analysis="See immutable METHOD_zh.md. Primary WW comparison at fixed W300 and secondary history comparisons. Task paired 20000 draws seed 420104. New seeds equally weighted; seed 42 separate.",
    )
    save(EPLAN, plan, freeze=True)
    print("Frozen", sha(EPLAN), len(JOBS), len(qs))


def plan():
    p = read(EPLAN)
    assert sha(DIR / "panel.json") == p["panel"]
    for k, h in p["scripts"].items():
        assert sha(HERE.parents[1] / k) == h
    return p


def checked(file):
    f = DIR / (file + ".jsonl")
    assert sha(f) == read(DIR / "panel.json")["files"][f.name]
    return records(f)


def receipt(name):
    p = plan()
    for seed in (142, 242):
        job = f"{seed}_WW"
        audit = read(HERE / f"results/training-{seed}.json")
        assert (
            audit["plan"]
            == p["jobs"][job]["training_plan"]
            == sha(location(job)[0] / "plan.json")
        )
        assert audit["model"] == identity(job)["meta"]
    model = identity(name)
    if "meta" in p["jobs"][name]:
        assert model == p["jobs"][name]
    return dict(name=name, model=model, plan=sha(EPLAN))


def start(name, script):
    assert Path(script).resolve() == DECODER
    info = receipt(name)
    qs = checked("prompts")
    assert len(qs) == read(EPLAN)["requests"] and all(
        set(q) == {"id", "prompt", "examples"} and not q["examples"] for q in qs
    )
    folder = EV / name
    save(folder / "identity.json", info, freeze=True)
    return name, folder, qs


def weights(name):
    from weights import restore

    path, arm, n = location(name)
    return restore(arm, n, source=path)


if __name__ == "__main__":
    prepare()
