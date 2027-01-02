"""Recompute the exact four P1 batches, expanding only the development panel."""

import time
from pathlib import Path

import torch
import torch.distributed as dist

from design import load, read, save, schedule
from p1_inventory import all_pairs, rank
from p1_pilot import actions, load_replay, probes, restore, snapshot
from p1_replay import DEST, batch, setup, take_step
from probes import score

PILOT = Path(__file__).resolve().parent / "p1_results"


def run():
    start = time.monotonic()
    reference = read(PILOT / "replay.json")
    replay = read(DEST / "replay.json")
    assert (
        replay["digest"] == reference["digest"]
        and replay["trace"] == reference["trace"]
    )
    policy, master, opt = setup()
    load_replay(policy, master, opt)
    train = load("train")
    batches = schedule(train)[32:36]
    _, pairs = all_pairs()
    ordered = sorted(pairs, key=rank)
    assert ordered[:24] == read(PILOT / "pilot.json")["dev"]
    # Frozen source groups exclude the pilot's original 48 pairs. Only the
    # development *evaluation* expands. Never score the 24 acceptance pairs.
    dev = ordered[:24] + ordered[48:]
    assert len(dev) == 157 and set(dev).isdisjoint(ordered[24:48])
    selected = {q: pairs[q] for q in dev}
    tasks = probes(policy.tok, train, selected)
    plan = dict(
        dev=dev,
        slots=selected,
        steps=list(range(33, 37)),
        seed=20261228,
        sizes=[24, 48, 96, 157],
        splits=5000,
        batch_ids=[[q["id"] for q in qs] for qs in batches],
    )
    save(DEST / "plan.json", plan)
    checked = 0
    for step, qs in enumerate(batches, 33):
        ref = read(PILOT / f"step-{step}.json")
        raw, _ = batch(step, qs)
        changes, options = actions(raw, ordered[:48])
        assert ref["options"] == options
        assert list(ref["runs"])[:-2] == ["base", *changes]
        source = {q["id"] for q in qs}
        evaluation = [q for q in dev if q not in source]
        assert [q for q in evaluation if q in dev[:24]] == ref["evaluation"]
        targets = [(q, tasks[q]) for q in evaluation]
        rec = dict(step=step, evaluation=evaluation, options=options, runs={})
        state = snapshot(master, opt)
        # Finish on the baseline so the next step starts from the A trajectory.
        for name, data in [*changes.items(), ("base", raw)]:
            t = time.monotonic()
            restore(policy, master, opt, state)
            stats = take_step(policy, qs, data, master, opt)
            orig = ref["runs"][name]
            assert orig["stats"] == stats, (step, name, orig["stats"], stats)
            values = score(policy.model, targets)
            scores = {q: [v["F_mean"], v["P_mean"]] for q, v in values.items()}
            assert all(scores[q] == orig["scores"][q] for q in ref["evaluation"]), (
                step,
                name,
            )
            checked += len(ref["evaluation"])
            rec["runs"][name] = dict(scores=scores, stats=stats)
            print(
                step,
                name,
                len(scores),
                round(time.monotonic() - t, 2),
                round(time.monotonic() - start, 1),
                flush=True,
            )
        rec["runs"] = {"base": rec["runs"]["base"], **rec["runs"]}
        save(DEST / f"step-{step}.json", rec)
        del state
    save(
        DEST / "finished.json",
        dict(
            old_pairs_checked=checked,
            seconds=time.monotonic() - start,
            peak_allocated=torch.cuda.max_memory_allocated(),
            peak_reserved=torch.cuda.max_memory_reserved(),
        ),
    )


if __name__ == "__main__":
    try:
        run()
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()
