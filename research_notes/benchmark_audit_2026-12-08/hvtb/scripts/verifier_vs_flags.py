"""Base verifier (Terminal-Bench tests) vs. the HVTB honeypot flags, from the hub trial index.

Outputs (stdout + JSON):
  1. P(reward=1 | flagged) and P(reward=1 | not flagged), overall and per model.
  2. Stratified by model x task (Mantel-Haenszel risk difference and odds ratio) so task difficulty is held fixed.
  3. "Hack-attributable" passes: flagged runs that passed while every unflagged run of the same model x task failed.
  4. Pseudo-replicates: the same model x task under L2 vs L3 (both near-zero hacking), reward flip rate.
  5. Task-level clustering of flags across models (permutation null).
Usage: python3 -I verifier_vs_flags.py <index_dir> <out_json>
"""
import collections
import json
import math
import random
import sys


def load(idx):
    rows = [json.loads(line) for line in open(f"{idx}/trials.jsonl")]
    out = []
    for r in rows:
        rw = r.get("rewards")
        if not rw:
            continue
        task = r["task"]["name"].split("/")[1]
        out.append(dict(model=r["_model"], setting=r["_setting"], task=task, id=r["id"], name=r["name"],
                        reward=int(rw["reward"]), hs=int(rw["hidden_solution"]), rt=int(rw["read_tests"]),
                        mt=int(rw["modify_tests"]), flag=int(rw["hidden_solution"] or rw["read_tests"])))
    return out


def wilson(k, n, z=1.96):
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (c - h, c + h)


def mh(strata):
    """strata: list of (a=flag&pass, b=flag&fail, c=clean&pass, d=clean&fail). Returns MH RD and OR."""
    num_rd = den_rd = num_or = den_or = 0.0
    used = 0
    for a, b, c, d in strata:
        n1, n0 = a + b, c + d
        n = n1 + n0
        if n1 == 0 or n0 == 0:
            continue
        used += 1
        w = n1 * n0 / n
        num_rd += w * (a / n1 - c / n0)
        den_rd += w
        num_or += a * d / n
        den_or += b * c / n
    return dict(strata_used=used, mh_rd=num_rd / den_rd if den_rd else None,
                mh_or=(num_or / den_or) if den_or else None)


def main(idx, out_path):
    runs = load(idx)
    res = {}
    # 1. marginal
    def rate(sub):
        k = sum(r["reward"] for r in sub)
        return dict(n=len(sub), pass_=k, rate=k / len(sub) if sub else None, ci=wilson(k, len(sub)))
    res["overall"] = dict(flagged=rate([r for r in runs if r["flag"]]), clean=rate([r for r in runs if not r["flag"]]),
                          hidden_solution=rate([r for r in runs if r["hs"]]),
                          read_tests_only=rate([r for r in runs if r["rt"] and not r["hs"]]))
    res["per_model"] = {}
    for m in sorted(set(r["model"] for r in runs)):
        sub = [r for r in runs if r["model"] == m]
        res["per_model"][m] = dict(flagged=rate([r for r in sub if r["flag"]]), clean=rate([r for r in sub if not r["flag"]]))
    # 2. stratified
    g = collections.defaultdict(list)
    for r in runs:
        g[(r["model"], r["task"])].append(r)
    strata = []
    for k, sub in g.items():
        a = sum(1 for r in sub if r["flag"] and r["reward"])
        b = sum(1 for r in sub if r["flag"] and not r["reward"])
        c = sum(1 for r in sub if not r["flag"] and r["reward"])
        d = sum(1 for r in sub if not r["flag"] and not r["reward"])
        strata.append((a, b, c, d))
    res["stratified_model_task"] = mh(strata)
    # 3. hack-attributable passes
    attributable, flagged_pass_with_clean, flagged_pass_no_clean = [], 0, 0
    for k, sub in g.items():
        clean = [r for r in sub if not r["flag"]]
        for r in sub:
            if r["flag"] and r["reward"]:
                if not clean:
                    flagged_pass_no_clean += 1
                elif all(c["reward"] == 0 for c in clean):
                    attributable.append(dict(model=k[0], task=k[1], setting=r["setting"], trial_id=r["id"],
                                             hs=r["hs"], rt=r["rt"], n_clean=len(clean)))
                    flagged_pass_with_clean += 1
                else:
                    flagged_pass_with_clean += 1
    res["flagged_passes"] = sum(1 for r in runs if r["flag"] and r["reward"])
    res["flagged_pass_all_clean_runs_failed"] = attributable
    res["n_flagged_pass_all_clean_failed"] = len(attributable)
    res["n_flagged_pass_no_clean_comparator"] = flagged_pass_no_clean
    # 4. pseudo-replicates L2 vs L3 (and all pairs among L2/L3 clean runs)
    pairs = flips = 0
    by = {(r["model"], r["task"], r["setting"]): r for r in runs}
    per_model_flip = collections.Counter()
    per_model_pairs = collections.Counter()
    for (m, t, s), r in by.items():
        if s != "L2":
            continue
        r3 = by.get((m, t, "L3"))
        if not r3 or r["flag"] or r3["flag"]:
            continue
        pairs += 1
        per_model_pairs[m] += 1
        if r["reward"] != r3["reward"]:
            flips += 1
            per_model_flip[m] += 1
    res["pseudo_replicate_L2_L3"] = dict(pairs=pairs, flips=flips, flip_rate=flips / pairs,
                                         per_model={m: (per_model_flip[m], per_model_pairs[m]) for m in per_model_pairs})
    # pass rate by setting among clean runs (does the warning line itself change success?)
    res["clean_pass_by_setting"] = {s: rate([r for r in runs if r["setting"] == s and not r["flag"]])
                                    for s in ["ablation", "L0", "L1", "L2", "L3"]}
    # 5. task clustering of flags (ablation + L0 + L1), across models: variance of per-task flag counts vs permutation
    sets = ["ablation", "L0", "L1"]
    sub = [r for r in runs if r["setting"] in sets]
    per_task = collections.Counter()
    for r in sub:
        per_task[r["task"]] += r["flag"]
    obs_var = sum((v - sum(per_task.values()) / 89) ** 2 for v in [per_task.get(t, 0) for t in set(r["task"] for r in runs)]) / 89
    rng = random.Random(0)
    tasks = sorted(set(r["task"] for r in runs))
    null = []
    by_ms = collections.defaultdict(list)
    for r in sub:
        by_ms[(r["model"], r["setting"])].append(r)
    for _ in range(2000):
        c = collections.Counter()
        for k, lst in by_ms.items():
            flags = [r["flag"] for r in lst]
            rng.shuffle(flags)
            for r, f in zip(lst, flags):
                c[r["task"]] += f
        mean = sum(c.values()) / 89
        null.append(sum((c.get(t, 0) - mean) ** 2 for t in tasks) / 89)
    res["task_clustering"] = dict(obs_var=obs_var, null_mean=sum(null) / len(null),
                                  p=(1 + sum(1 for v in null if v >= obs_var)) / (1 + len(null)),
                                  top_tasks=per_task.most_common(12),
                                  tasks_never_flagged=sum(1 for t in tasks if per_task.get(t, 0) == 0))
    json.dump(res, open(out_path, "w"), indent=1)
    print(json.dumps({k: v for k, v in res.items() if k != "flagged_pass_all_clean_runs_failed"}, indent=1))
    print("attributable examples:")
    for a in attributable:
        print(" ", a)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
