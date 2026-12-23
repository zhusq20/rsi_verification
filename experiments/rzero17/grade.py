"""Offline scoring. Report the published code's first pass separately from MathRuler."""

from collections import Counter
import json
import multiprocessing as mp
import os
from pathlib import Path
import signal
import sys

from evaluation import datasets_loader as loader
from mathruler.grader import extract_boxed_content, grade_answer

ROOT = Path(os.environ["REPO"]) / "data/rzero-math7"
SETS = json.loads((ROOT / "test.json").read_text())
HANDLERS = {key: loader.get_dataset_handler(key) for key in SETS}
COMPETITIONS = ("amc", "aime2024", "aime2025")


def timeout(*_):
    raise TimeoutError()


def protect(fn, *args):
    previous = signal.signal(signal.SIGALRM, timeout)
    signal.alarm(15)
    try:
        return int(bool(fn(*args))), None
    except Exception as exc:
        return 0, type(exc).__name__
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, previous)


def score(row):
    task, idx = row["task"], row["id"]
    text = row.pop("response")
    ref = SETS[task][idx]["answer"]
    upstream, err = protect(HANDLERS[task].compare_answer, text, ref)
    if task == "math":
        ref = extract_boxed_content(ref)
        assert ref not in ("", "None")
    pred = extract_boxed_content(text)
    alt, err2 = (0, None) if pred in ("", "None") else protect(grade_answer, pred, ref)
    return dict(
        row, upstream_local=upstream, mathruler=alt, prediction=pred, errors=[err, err2]
    )


def summarize(rows, mode):
    metrics = {}
    for task, data in SETS.items():
        sample = mode == "paper_decoding" and task in COMPETITIONS
        target_mode = "sample32" if sample else "greedy"
        n = 32 if sample else 1
        subset = [r for r in rows if r["mode"] == target_mode and r["task"] == task]
        target = {(i, j) for i in range(len(data)) for j in range(n)}
        assert (
            len(subset) == len(target)
            and {(r["id"], r["sample"]) for r in subset} == target
        )
        metrics[task] = dict(
            problems=len(data),
            outputs=len(subset),
            mathruler=100 * sum(r["mathruler"] for r in subset) / len(subset),
            upstream_local=100 * sum(r["upstream_local"] for r in subset) / len(subset),
            limit=sum(r["finish"] == "length" for r in subset),
            errors=dict(Counter(e for r in subset for e in r["errors"] if e)),
        )
    avg = {
        key: sum(r[key] for r in metrics.values()) / len(metrics)
        for key in ["mathruler", "upstream_local"]
    }
    return dict(macro=avg, by_task=metrics)


def grade(stage):
    path = Path(os.environ["STORAGE_PATH"]) / "evaluation" / stage
    shards = [
        path / f"{mode}-{i}.jsonl" for mode in ("greedy", "sample32") for i in range(8)
    ]

    def items():
        # The model can generate Unicode paragraph separators inside a JSON string.
        for shard in shards:
            with shard.open() as src:
                for line in src:
                    yield json.loads(line)

    with mp.get_context("fork").Pool(16) as pool:
        rows = list(pool.imap(score, items(), chunksize=8))
    result = {mode: summarize(rows, mode) for mode in ["paper_decoding", "all_greedy"]}
    (path / "scores.jsonl").write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
    )
    (path / "summary.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    grade(sys.argv[1])
