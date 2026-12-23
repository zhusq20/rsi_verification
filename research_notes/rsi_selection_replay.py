"""Offline selection sensitivity in two archived audits. No training or model calls.

From rsi_verification/ run
    python3 -I research_notes/rsi_selection_replay.py > research_notes/rsi_selection_replay.json
"""

import csv
import json
import math
import re
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path
from statistics import mean

AUDIT = Path(__file__).resolve().parent / "benchmark_audit_2026-12-08"


def posttrainbench():
    """Compare two single-vote rules on the same pool, using exact (unrounded) scores."""
    pools = defaultdict(list)
    with (AUDIT / "posttrainbench/runs_verdicts.csv").open(newline="") as f:
        for r in csv.DictReader(f):
            if r["in_index"] != "True" or r["n_slots"] != "3" or r["accuracy"] in ("", "None"):
                continue
            assert r["s2_model"] == r["s3_model"] == "gpt-5.6-terra"
            votes = tuple(r[f"s{i}_contam"] for i in (1, 2, 3))
            assert set(votes) <= {"True", "False"}
            agent = re.sub(r"_run\d+$", "", r["experiment"])
            pools[agent, r["benchmark"], r["base_model"]].append(
                (r["run_dir"], float(r["accuracy"]), votes, r["s1_model"])
            )

    def best(rows, slot):
        keep = [(score, name) for name, score, votes, _ in rows if votes[slot] == "False"]
        top = max((score for score, _ in keep), default=None)
        return {name for score, name in keep if score == top}

    def summary(group_list):
        counts = Counter()
        by_agent = defaultdict(list)
        for agent, rows in group_list:
            assert len({r[0] for r in rows}) == len(rows)
            left, right = best(rows, 1), best(rows, 2)
            switch = bool(left and right and left.isdisjoint(right))
            lost = bool(left) != bool(right)
            by_agent[agent].append(switch or lost)
            disagreements = sum(v[1] != v[2] for _, _, v, _ in rows)
            counts.update(
                groups=1, runs=len(rows), votes_differ=disagreements,
                groups_with_disagreement=int(disagreements > 0),
                different_winner=int(switch), one_empty=int(lost),
                both_empty=int(not left and not right),
                tie_with_common_winner=int(bool(left & right) and left != right),
                changed=int(switch or lost),
                majority_empty=int(all(v.count("True") >= 2 for _, _, v, _ in rows)),
                any_flag_empty=int(all("True" in v for _, _, v, _ in rows)),
            )
        leave_one_out = [mean(x for a, xs in by_agent.items() if a != drop for x in xs)
                         for drop in by_agent]
        return dict(counts, agents=len(by_agent),
                    changed_rate=counts["changed"] / counts["groups"],
                    leave_one_agent_out=[min(leave_one_out), max(leave_one_out)])

    by_task = defaultdict(list)
    for (agent, task, _), rows in pools.items():
        if len(rows) >= 2:
            by_task[task].append((agent, rows))
    human = by_task["humaneval"]
    rest = [g for task, groups in by_task.items() if task != "humaneval" for g in groups]
    return {
        "scored_three_vote_runs": sum(map(len, pools.values())),
        "singletons_excluded": sum(len(v) == 1 for v in pools.values()),
        "all": summary(human + rest),
        "by_benchmark": {t: summary(gs) for t, gs in sorted(by_task.items())},
        "other_five": summary(rest),
        "humaneval_all_three_terra": summary(
            [(a, rs) for a, rs in human if all(r[3] == "gpt-5.6-terra" for r in rs)]
        ),
    }


def three_candidates(pairs):
    """Choose a task uniformly, then distinct models uniformly without replacement."""
    by_task = defaultdict(dict)
    for task, model, dev, final in pairs:
        if dev:
            assert model not in by_task[task]
            by_task[task][model] = 1 - final
    tasks = [d for d in by_task.values() if len(d) >= 3]
    # Mean under independent permutations of failure labels *within each model*.
    # A triple has distinct models, so its expected product factors exactly.
    by_model = defaultdict(list)
    for outcomes in tasks:
        for model, miss in outcomes.items():
            by_model[model].append(miss)
    rates = {m: mean(values) for m, values in by_model.items()}
    shuffled = [mean(math.prod(rates[m] for m in triple) for triple in combinations(d, 3))
                for d in tasks]
    observed = {k: [math.comb(sum(d.values()), k) / math.comb(len(d), k) for d in tasks]
                for k in (1, 2, 3)}
    loo = [mean(observed[3][:i] + observed[3][i + 1:]) for i in range(len(tasks))]
    return {
        "tasks": len(tasks), "models": len(by_model), "dev_passes": sum(map(len, tasks)),
        "final_misses": sum(sum(d.values()) for d in tasks),
        "all_miss": {k: mean(v) for k, v in observed.items()},
        "iid_using_task_mean_cubed": mean(observed[1]) ** 3,
        "within_model_permutation_expectation_three": mean(shuffled),
        "leave_one_task_out_three": [min(loo), max(loo)],
    }


def frontiercs2():
    """Match original evaluations to the same run and payload in development."""
    dev, final = defaultdict(list), {}
    with (AUDIT / "frontiercs2/verifs.jsonl").open() as f:
        for line in f:
            r = json.loads(line)
            if r["kind"] != "main" or r["status"] != "passed":
                continue  # status is whether the evaluation completed
            if not (r["payload"] and r["dataset"]) or r["beats_reference"] not in (0, 1):
                continue
            key = (r["task"], r["model"], r["run_id"], r["payload"])
            record = (r["dataset"], int(r["beats_reference"]))
            if r["mode"] == "train":
                dev[key].append(record)
            elif r["mode"] == "eval":
                assert key not in final
                final[key] = record
    matched, single = [], []
    for key, (eval_data, passed) in final.items():
        if not dev.get(key) or len(set(dev[key])) != 1:
            continue  # no match or conflicting development records
        dev_data, ready = dev[key][0]
        assert dev_data != eval_data
        row = (key[0], key[1], ready, passed)
        matched.append(row)
        if len(dev[key]) == 1:
            single.append(row)

    def summarize(pairs):
        included = Counter((dev, final) for _, _, dev, final in pairs)
        by_task = Counter(t for t, _, d, f in pairs if d and not f)
        return dict(pairs=len(pairs), tasks=len({p[0] for p in pairs}),
                    counts_by_dev_then_final=[[included[i, j] for j in (0, 1)] for i in (0, 1)],
                    dev_pass_final_fail_tasks=len(by_task),
                    largest_two_miss_counts=by_task.most_common(2),
                    three_candidates=three_candidates(pairs))

    return {
        "eligible_finals": len(final), "same_payload": len(dev.keys() & final.keys()),
        "consistent_dev": summarize(matched), "exactly_one_dev": summarize(single),
    }


if __name__ == "__main__":
    print(json.dumps({"posttrainbench": posttrainbench(), "frontiercs2": frontiercs2()}, indent=2))
