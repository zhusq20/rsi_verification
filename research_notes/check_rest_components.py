"""Exercise pinned ETH reward noise and Guided-ReST's data builder on archived responses.

Use cached files or pass the two repository roots in that order. No model training or network needed.
"""

import hashlib
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq


ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / "runs/tango/paper-baseline-02"
CACHE = ROOT / "data/upstream/rest-check"
SEED = 42


def check_files(eth, guided):
    files = [
        (
            eth,
            "src/data/base.py",
            "02a90a80c055dbdac44650c10892974b875eaa4c9a8a3751789c7b469f74d6a9",
        ),
        (
            eth,
            "src/configs.py",
            "624e19babd1cfdb507972269e24fa5241ce8b7ae7e25291df0c66a1450c8a861",
        ),
        (
            eth,
            "src/reward_almost_correct.py",
            "e1b1a4b03a4408405a67d193d672419e71abb3066ff5afb14ac12a730c516c41",
        ),
        (
            guided,
            "recipe/countdown/main_data.py",
            "0e21164d30fcb306a9e681412d7c7bad4274154b498a20c6c5b324c4581db662",
        ),
        (
            guided,
            "recipe/countdown/config/data.yaml",
            "bf824785451c1bbdba3611410d5d222a5cbda56ea69f91183f5a85fd8dd7d4e8",
        ),
    ]
    for base, name, digest in files:
        path = base / name
        if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError(f"Unexpected upstream file: {path}")


def candidates():
    prompts = {
        q["id"]: q["prompt"]
        for q in map(json.loads, (RUN / "train.jsonl").read_text().splitlines())
    }
    for m in map(json.loads, (RUN / "metrics.jsonl").read_text().splitlines()):
        if m["mode"] != "generator":
            continue
        data = json.loads((RUN / (m["stage"] + ".json")).read_text())
        for i, (a, v) in enumerate(zip(data["answers"], data["reviews"], strict=True)):
            assert i == v["answer_index"] and a["id"] == v["id"]
            yield {
                "prompt": [{"role": "user", "content": prompts[a["id"]]}],
                "response": [{"role": "assistant", "content": a["solution"]}],
                "clean": v["truth"],
            }


def check_guided(guided, rows, scores):
    # Scores are injected into a copy before upstream applies score > 0.
    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        (root / "raw").mkdir()
        (root / "out").mkdir()
        raw = [dict(r, score=s) for r, s in zip(rows, scores, strict=True)]
        pq.write_table(pa.Table.from_pylist(raw), root / "raw/train_0.parquet")
        subprocess.run(
            [
                sys.executable,
                str(guided / "recipe/countdown/main_data.py"),
                "model_name=offline",
                f"data_dir={root}/raw",
                f"output_dir={root}/out",
            ],
            cwd=root,
            check=True,
            stdout=sys.stderr,
            env=dict(
                os.environ,
                HF_HOME=str(root / "hf"),
                HF_DATASETS_DISABLE_PROGRESS_BARS="1",
            ),
        )
        actual = pq.read_table(root / "out/train.parquet").to_pylist()
        expected = [
            {"messages": r["prompt"] + r["response"]} for r in raw if r["score"] == 1
        ]
        assert actual == expected
        return len(actual)


def run(eth=CACHE / "llm-verifier-noise", guided=CACHE / "guided-rest"):
    check_files(eth, guided)
    os.environ.update(
        HF_HUB_OFFLINE="1",
        HF_DATASETS_OFFLINE="1",
        WANDB_MODE="disabled",
        CUDA_VISIBLE_DEVICES="",
    )
    # Import the original file directly to avoid initializing unrelated dataset loaders.
    sys.path.insert(0, str(eth))
    spec = importlib.util.spec_from_file_location("eth_mixup", eth / "src/data/base.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    rows = list(candidates())
    labels = [r["clean"] for r in rows]
    assert len(labels) == 240 and sum(labels) == 16
    result = {
        "run": RUN.name,
        "seed": SEED,
        "positive": sum(labels),
        "negative": labels.count(False),
    }
    for name, tpr, fpr in [("clean", 1, 0), ("FP-10", 1, 0.1), ("FN-10", 0.9, 0)]:
        noise = mod.Mixup(strategy=mod.MixupStrategies.UNIFORM, TPR=tpr, FPR=fpr)
        np.random.seed(SEED)
        scores = noise.mixup_rewards(labels)
        draws = np.random.RandomState(SEED).uniform(size=len(labels))
        assert np.array_equal(scores, draws < np.where(labels, tpr, fpr))
        fp = sum(not y and s == 1 for y, s in zip(labels, scores, strict=True))
        fn = sum(y and s == 0 for y, s in zip(labels, scores, strict=True))
        assert (fp, fn) == (noise.realized_FP, noise.realized_FN)
        result[name] = {
            "fp": fp,
            "fn": fn,
            "rows_checked": check_guided(guided, rows, scores),
        }
    # Deterministic probes for cases where the caller might expect a flip or a mask.
    noise = mod.Mixup(strategy=mod.MixupStrategies.UNIFORM, TPR=0, FPR=1)
    assert noise.mixup_rewards([False, True]) == [1.0, 0.0]
    result["oracle_argument"] = noise.mixup_rewards(
        [False, True], oracle_rewards=[False, True]
    )
    noise.strategy = mod.MixupStrategies.FORMAT
    result["empty_format"] = noise.mixup_rewards(
        [False], items=[{"completion_extracted": ""}]
    )
    assert result["oracle_argument"] == [0.0, 1.0]
    assert result["empty_format"] == [1.0]
    return result


if __name__ == "__main__":
    if not __debug__ or len(sys.argv) not in (1, 3):
        raise SystemExit(
            "Usage: python check_rest_components.py [ETH_ROOT GUIDED_ROOT]"
        )
    print(json.dumps(run(*[Path(p).resolve() for p in sys.argv[1:]]), indent=2))
