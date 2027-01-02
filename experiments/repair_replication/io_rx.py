"""Data adapter for the unchanged experiments.relapse.greedy_rx decoder (run via -m)."""

from replica import BASE, RX, PLAN, OUT, HERE, SEED, ENDPOINTS, RUNS
from selection import read, records, save, sha, jsonl, STOPS
from pathlib import Path

__all__ = ["jsonl", "STOPS", "save", "records", "sha", "start", "weights"]
SRC = {"p0": RX, "supp": RX / "supplement", "cf": BASE}
N = {"p0": 293, "supp": 251, "cf": 320}
EV = OUT / "eval"
EPLAN = OUT / "evaluation-plan.json"
DECODER = HERE.parent / "relapse/greedy_rx.py"


def checked(panel, what):
    folder = SRC[panel]
    cfg = folder / ("eval-plan.json" if panel == "cf" else "evaluation-plan.json")
    assert sha(cfg) == read(PLAN)["panels"][str(cfg.relative_to(RUNS))]
    prefix = "" if panel == "cf" else "p0-"
    fn = (
        "panel.jsonl"
        if panel == "cf" and what == "roster"
        else prefix + what + ".jsonl"
    )
    assert sha(folder / fn) == read(cfg)["files"][fn]
    return records(folder / fn)


def roster(panel):
    qs = [q for q in checked(panel, "roster") if panel != "cf" or q["panel"] == "cf"]
    assert (
        len(qs)
        == N[panel]
        == len({q["id"] for q in qs})
        == len({q["cf_id"] for q in qs})
    )
    return qs


def questions(panel, kind):
    suffixes = ["0", "1", "full"] if panel == "cf" else ["0", "1"]
    ids = [q["id"] + "-" + suffix for q in roster(panel) for suffix in suffixes]
    rows = {r["id"]: r for r in checked(panel, kind)}
    return [rows[k] for k in ids]


def identity(arm):
    f = OUT / arm
    assert arm in ENDPOINTS and read(f / "complete.json")["plan_sha"] == sha(PLAN)
    meta = sha(f / "model-400.json")
    assert read(f / "verified-400.json") == dict(arm=arm, step=400, meta=meta)
    return meta


def prepare():
    hashes = {}
    for panel in SRC:
        inputs = questions(panel, "prompts")
        key = questions(panel, "questions")
        assert all(
            q == dict(id=k["id"], prompt=k["prompt"], examples=[])
            for q, k in zip(inputs, key, strict=True)
        )
        if panel != "cf":
            for i, r in enumerate(roster(panel)):
                a, b = key[2 * i : 2 * i + 2]
                j = r["anchor"]
                assert a["examples"][j] == b["examples"][j]
                assert (
                    a["examples"][1 - j] == b["hidden"][0]
                    and b["examples"][1 - j] == a["hidden"][0]
                )
                assert a["hidden"][1:] == b["hidden"][1:] and len(a["hidden"]) == 8
        path = OUT / f"{panel}-prompts.jsonl"
        jsonl(path, inputs)
        hashes[panel] = sha(path)
    ids = {panel: {q["cf_id"] for q in roster(panel)} for panel in SRC}
    assert ids["supp"] <= ids["cf"] and not ids["p0"] & ids["cf"]
    files = [
        Path(__file__).resolve(),
        DECODER,
        HERE / "grade_replica.py",
        HERE.parent / "p0_codecontests/evaluate_p0.py",
        HERE.parent / "signal_replay/evaluate.py",
        HERE.parent / "full_rl/rollout.py",
    ]
    save(
        EPLAN,
        dict(
            training=sha(PLAN),
            seed=SEED,
            panels=N,
            prompts=hashes,
            files={str(f.relative_to(HERE.parents[1])): sha(f) for f in files},
            decoding="Greedy full prefill; max 4096 output tokens incl stop, capacity 6144, refill every 64. One job per arm/panel, CF only 320 tasks, no development or CURE prompts.",
            arms=list(ENDPOINTS),
        ),
        freeze=True,
    )
    print(SEED, "evaluation frozen", sha(EPLAN), N)


def check_plan():
    p = read(EPLAN)
    assert p["training"] == sha(PLAN) and p["seed"] == SEED
    for k, v in p["files"].items():
        assert sha(HERE.parents[1] / k) == v, k
    return p


def start(name, script):
    panel, arm = name.split("_")
    assert Path(script).resolve() == DECODER
    p = check_plan()
    path = OUT / f"{panel}-prompts.jsonl"
    assert sha(path) == p["prompts"][panel]
    rows = records(path)
    assert len(rows) == N[panel] * (3 if panel == "cf" else 2)
    assert all(
        set(q) == {"id", "prompt", "examples"} and not q["examples"] for q in rows
    )
    folder = EV / name
    folder.mkdir(exist_ok=True, parents=True)
    save(
        folder / "identity.json",
        dict(name=name, seed=SEED, model=identity(arm), plan=sha(EPLAN)),
        freeze=True,
    )
    return arm, folder, rows


def weights(arm):
    from weights import restore

    return restore(arm, 400, source=OUT)


if __name__ == "__main__":
    prepare()
