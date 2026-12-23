"""Check lineage, actual training steps, weights, data selection and evaluation coverage."""

from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import re
import sys

import pyarrow.parquet as pq
import yaml

from summary import STAGES, TASKS, SIZES


def training(path):
    with path.open(errors="replace") as stream:
        records = []
        for line in stream:
            if "(Runner pid=" not in line:
                continue
            line = re.sub(r"\x1b\[[0-9;]*[A-Za-z]", "", line)
            match = re.search(r"\(Runner pid=\d+\) (.*)", line)
            if match:
                records.append(match[1])
    log = "\n".join(records)
    config = json.JSONDecoder().raw_decode(log[log.index("{") :])[0]
    metrics = []
    for match in re.finditer(r"^Step (\d+)\n(.*?)(?=\n\n|\Z)", log, flags=re.M | re.S):
        m = yaml.safe_load(match[2])
        metrics.append(
            dict(
                step=int(match[1]),
                seconds=m["perf"]["time_per_step"],
                grad_norm=m["actor"]["grad_norm"],
                mean_reward=m["reward"]["overall"],
                format_score=m["reward"]["format"],
                accuracy=m["reward"]["accuracy"],
                clip_ratio=m["response_length"]["clip_ratio"],
            )
        )
    return config, metrics


def check_run(root, key, event):
    cfg, training_steps = training(root / "logs" / f"{key}.log")
    questioner = key.startswith("q")
    n, steps = (4, 5) if questioner else (5, 15)
    worker = cfg["worker"]
    actor = worker["actor"]
    assert (
        cfg["trainer"]["max_steps"] == steps
        and cfg["trainer"]["experiment_name"] == key
    )
    assert [r["step"] for r in training_steps] == list(range(1, steps + 1))
    assert all(math.isfinite(x) for row in training_steps for x in row.values())
    assert (
        cfg["algorithm"]["kl_coef"] == 0.01 and cfg["data"]["rollout_batch_size"] == 512
    )
    assert actor["global_batch_size"] == 128 and actor["optim"]["lr"] == 1e-6
    assert actor["optim"]["weight_decay"] == 0.01
    rollout = worker["rollout"]
    assert (rollout["n"], rollout["temperature"], rollout["top_p"]) == (n, 1.0, 0.99)
    assert rollout["response_length"] == 4096
    assert cfg["data"]["train_files"] == event["data"]
    assert actor["model"]["model_path"] == event["initial"]
    weights = json.loads((root / "logs" / f"{key}.weights.json").read_text())
    assert weights["parameters_changed"] > 0
    files = sorted((root / "models" / key).glob("*.safetensors"))
    assert files
    digests = {}
    for file in files:
        digest = hashlib.sha256()
        with file.open("rb") as f:
            for chunk in iter(lambda: f.read(16 << 20), b""):
                digest.update(chunk)
        digests[file.name] = digest.hexdigest()
    return dict(
        steps=training_steps,
        total_seconds=round(sum(r["seconds"] for r in training_steps), 3),
        sampled_outputs=512 * n * steps,
        weights=weights,
        sha256=digests,
    )


def eval_records(root, key):
    directory = root / "evaluation" / key
    with (directory / "scores.jsonl").open() as f:
        scores = [json.loads(line) for line in f]
    targets = {}
    result = {}
    for task, n in zip(TASKS, SIZES):
        by_mode = {"greedy": 1}
        if task in ("amc", "aime2024", "aime2025"):
            by_mode["sample32"] = 32
        for mode, count in by_mode.items():
            rows = [r for r in scores if r["task"] == task and r["mode"] == mode]
            assert len(rows) == n * count
            assert {(r["id"], r["sample"]) for r in rows} == {
                (i, j) for i in range(n) for j in range(count)
            }
            for r in rows:
                targets[task, mode, r["id"], r["sample"]] = r
            if mode != list(by_mode)[-1]:
                continue
            result[task] = dict(
                outputs=len(rows),
                correct=sum(r["mathruler"] for r in rows),
                missing_box=sum(r["prediction"] in ("", "None", None) for r in rows),
                truncated=sum(r["finish"] == "length" for r in rows),
                grader_errors=sum(any(r["errors"]) for r in rows),
                neither_correct=sum(
                    not (r["mathruler"] or r["upstream_local"]) for r in rows
                ),
            )
    assert len(targets) == len(scores) == 6066
    for file in directory.glob("*-*.jsonl"):
        with file.open() as f:
            for line in f:
                obj = json.loads(line)
                r = targets.pop((obj["task"], obj["mode"], obj["id"], obj["sample"]))
                assert (obj["finish"], obj["generated_ids"]) == (
                    r["finish"],
                    r["generated_ids"],
                )
    assert not targets
    return result


def pool_counts(root, name, selection, questions):
    # Missing answer boxes appear as the string "None", which can win a vote.
    pool = root / "generated_question"
    records = []
    for i in range(8):
        raw = json.loads((pool / f"{name}_{i}.json").read_text())
        votes = json.loads((pool / f"{name}_{i}_results.json").read_text())
        assert len(raw) == 1000
        assert [r["question"] for r in raw if r["score"] == 0] == [
            v["question"] for v in votes
        ]
        records.extend(votes)
    assert len(records) == selection["scored"] == selection["parsed"]
    band = [v for v in records if 3 <= v["votes"] <= 7]
    valid = [v for v in band if v["answer"] not in ("", "None")]
    final = [v for v in valid if not v["upstream_excluded"]]
    assert [(r["problem"], r["answer"], r["score"]) for r in questions] == [
        (v["question"], v["answer"], v["votes"] / 10) for v in final
    ]
    return dict(
        within_vote_band=len(band),
        winner_missing_in_band=len(band) - len(valid),
        other_exclusions_in_band=len(valid) - len(final),
        none_votes=sum(v["results"].count("None") for v in records),
        voter_timeouts=sum(
            (root / "logs" / f"{name}.vote.{i}.log")
            .read_bytes()
            .count(b"GRADER TIMEOUT")
            for i in range(8)
        ),
    )


def challenger_checks(root):
    records = root / "train_records"
    jobs = [
        p
        for p in sorted(records.glob("vote_*.json"))
        if re.fullmatch(r"vote_\d+_\d+.json", p.name)
    ]
    assert len(jobs) == 15
    steps = []
    for i, file in enumerate(jobs):
        batch = json.loads(file.read_text())
        shards = sorted(records.glob(file.stem + "_gpu*_results.json"))
        assert len(shards) == 4
        results = [v for p in shards for v in json.loads(p.read_text())]
        assert len(batch) == len(results) == 2048
        valid = 0
        for item, result in zip(batch, results):
            assert item["question"] == result["question"] and "error" not in result
            if item["question"] and item["answer"]:
                assert len(result["results"]) == 10
                valid += 1
        issues = sum(
            p.read_bytes().count(b"TIMEOUT comparing")
            for p in records.glob(file.stem + "_gpu*.log")
        )
        steps.append(
            dict(round=1 + i // 5, step=1 + i % 5, valid=valid, grade_timeouts=issues)
        )
    return steps


def main(root):
    assert json.loads((root / "status.json").read_text())["stage"] == "complete"
    events = [
        json.loads(line) for line in (root / "events.jsonl").read_text().splitlines()
    ]
    mapping = {e["stage"]: e for e in events}
    expected = mapping["train_q1"]["initial"]
    assert Path(expected).name == "Qwen3-1.7B-Base"
    last = {"s": expected, "q": expected}
    tests = Path(__file__).resolve().parents[2] / "data/rzero-math7/test.json"
    assert (
        hashlib.sha256(tests.read_bytes()).hexdigest()
        == json.loads((root / "provenance" / "math7.json").read_text())["test.json"]
    )
    heldout = {
        " ".join(x["question"].split())
        for group in json.loads(tests.read_text()).values()
        for x in group
    }
    stats = dict(
        training={}, pools={}, evaluation={}, challenger_votes=challenger_checks(root)
    )
    for number in range(1, 4):
        name = f"pool{number}"
        selection = json.loads(
            (root / "generated_question" / f"{name}.selection.json").read_text()
        )
        questions = pq.read_table(
            root / "generated_question" / f"{name}.parquet"
        ).to_pylist()
        assert selection["generated"] == 8000 and selection["kept"] == len(questions)
        assert all(
            0.3 <= row["score"] <= 0.7 and row["answer"] not in ("", "None")
            for row in questions
        )
        probs = Counter(" ".join(r["problem"].split()) for r in questions)
        stats["pools"][name] = dict(
            selection,
            exact_test_matches=len(heldout & set(probs)),
            **pool_counts(root, name, selection, questions),
        )
        for role, n in (("q", 5), ("s", 15)):
            key = f"{role}{number}"
            event = mapping[f"train_{key}"]
            assert event["initial"] == last[role] and event["judge"] == last["s"]
            assert Path(event["data"]).name == (
                "prompts.parquet" if role == "q" else f"{name}.parquet"
            )
            stats["training"][key] = check_run(root, key, event)
            last[role] = str(
                Path(expected).parent
                / "models"
                / key
                / f"global_step_{n}/actor/huggingface"
            )
            if role == "q":
                assert mapping[f"candidate_{name}"]["model"] == last["q"]
                assert mapping[f"vote_{name}"]["model"] == last["s"]
    for stage in STAGES:
        stats["evaluation"][stage] = eval_records(root, stage)
    (root / "audit.json").write_text(json.dumps(stats, indent=2) + "\n")
    print("Verified 6 training runs, 3 pools, 4 evaluations and saved model digests.")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
