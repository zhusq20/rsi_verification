"""Run one round on one arm in the active scratch directory."""

import json
import os
from pathlib import Path
import sys
from concurrent.futures import ThreadPoolExecutor

from reward_noise import audit_round

sys.path.insert(0, os.environ["NEW"])
import pipeline as p


def checkpoint(role, generation):
    steps = 5 if role == "q" else 15
    return (
        p.FAST / "models" / f"{role}{generation}/global_step_{steps}/actor/huggingface"
    )


def run(generation):
    assert p.ARC.name == os.environ["RZERO_ARM"] == p.FAST.resolve().name
    assert p.ARC.parent == Path(os.environ["RUN"])
    pending = []
    s = p.BASE if generation == 1 else checkpoint("s", generation - 1)
    if generation == 1:
        dataset = p.FAST / "generated_question/pool1.parquet"
    else:
        q = p.train(
            "questioner",
            f"q{generation}",
            checkpoint("q", generation - 1),
            p.FAST / "prompts.parquet",
            s,
            pending,
        )
        dataset = p.make_pool(generation, q, s)
    name = f"s{generation}"
    s = p.train("solver", name, s, dataset, s, pending)
    noise = audit_round(p.ARC, generation)
    p.status("verified_rewards", round_no=generation, **noise)
    p.evaluate(name, s)
    for job in pending:
        job.result()
    summary = json.loads((p.ARC / "evaluation" / name / "summary.json").read_text())
    record = dict(
        round_no=generation,
        noise=noise,
        score=summary["paper_decoding"]["macro"]["mathruler"],
        greedy=summary["all_greedy"]["macro"]["mathruler"],
    )
    p.status("finished_round", **record)
    if generation == 3:
        p.status("complete", rounds=3)
    result = p.ARC / f"round{generation}.json"
    result.with_suffix(".tmp").write_text(json.dumps(record, indent=2) + "\n")
    result.with_suffix(".tmp").replace(result)


if __name__ == "__main__":
    with ThreadPoolExecutor(max_workers=2) as p.pool:
        try:
            run(int(sys.argv[1]))
        except Exception as exc:
            p.status("failed", error=str(exc))
            raise
