"""Recompute both reward paths and verify which policy supplied the next rollout."""

import argparse
import json
from pathlib import Path
from core import grade as pilot_grade
from paper_rewards import grade as author_grade
from paper_sft import read
from paper_rewards import score, reweight
from paper_train import metrics, plan


def audit(out):
    cfg = json.loads((out / "settings.json").read_text())
    grade = author_grade if cfg.get("grader") == "author" else pilot_grade
    stages = read(out / "metrics.jsonl")
    qs = read(out / "train.jsonl")
    panel = read(out / "eval.jsonl")
    assert not {x["prompt"] for x in panel} & {x["prompt"] for x in qs}
    assert cfg["noise"] == 0
    version = [0, 0]
    ema = None
    train = plan(cfg["warmup"], cfg["cycles"])
    names = ["initial"] + [f"step_{i + 1:03}" for i in range(len(train))]
    names.insert(cfg["warmup"] + 1, "after_warmup")
    names.extend(["final_fixed", "final"])
    fixed = None
    for m, stage in zip(stages, names, strict=True):
        assert stage == m["stage"]
        trace = json.loads((out / (stage + ".json")).read_text())
        assert m["versions"] == trace["versions"] == version
        ans, rec = trace["answers"], trace["reviews"]
        if stage.startswith("step_"):
            i = int(stage[5:]) - 1
            batch = qs[i * cfg["batch"] : (i + 1) * cfg["batch"]]
            mode = train[i]
        else:
            batch, mode = panel, "eval"
        assert trace["mode"] == mode == m["mode"]
        ng, nv = (
            (5, 1) if mode == "generator" else ((1, 1) if mode == "eval" else (1, 5))
        )
        assert len(rec) == len(ans) * nv == len(batch) * ng * nv
        if stage == "initial":
            fixed = ans
        if stage in ["after_warmup", "final_fixed"]:
            assert fixed == ans
        else:
            assert all(a["version"] == version[0] for a in ans)
        for i, a in enumerate(ans):
            q = batch[i // ng]
            assert a["id"] == q["id"]
            truth = grade(q["label"], a["solution"])
            for r in rec[i * nv : (i + 1) * nv]:
                assert (
                    r["truth"] == truth
                    and r["answer_index"] == i
                    and r["id"] == q["id"]
                )
                assert all(
                    r[k] == v
                    for k, v in score(a["solution"], r["review"], truth).items()
                )
        assert all(m[k] == v for k, v in metrics(rec).items())
        if mode != "eval":
            role = int(mode != "generator")
            version[role] += 1
            u = m["update"]
            assert (
                u["version"] == version[role]
                and u["changed_probe"] > 0
                and u["norm"] > 0
            )
            if role == 1:
                ema, w = reweight([r["truth"] for r in rec], ema)
                assert m["ema"] == ema and m["weights"] == w
            else:
                assert 0.000999 <= m["alpha"] <= 0.1
    assert json.loads((out / "complete.json").read_text()) == dict(
        generator=version[0], verifier=version[1]
    )
    for role in ("generator", "verifier"):
        active = [x for x in stages if x["mode"] == role and x["update"]["nonzero_adv"]]
        assert active, f"No policy gradient signal during {role} steps"
    if cfg["save"]:
        from safetensors import safe_open

        for k in ["warmup_verifier", "generator", "verifier"]:
            with safe_open(str(out / k / "model.safetensors"), framework="pt") as f:
                assert (
                    "model.embed_tokens.weight" in f.keys()
                    and "model.layers.27.self_attn.v_proj.weight" in f.keys()
                )
    print(
        "PASS: reward replay, EMA, interleaved versions, both policies active", version
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    audit(p.parse_args().out)
