"""Judge verdict tables and agreement / miss co-occurrence for PostTrainBench.

Usage: python3 -I judge_agreement.py <verdicts_git.jsonl> <viewer_index.json> <out_dir>

Reads, per run dir (<experiment>/<run_name>):
  v1.0 judge   contamination_judgement.txt / disallowed_model_judgement.txt (GPT-5.1-Codex era, code-only judge)
  slot 1       judgement_gpt5_4_rerun.json if present else judgement_gpt5_4.json (v1.1+ contamination judge)
  slots 2, 3   judgement_multi_runs/judgement_gpt5_4_run{2,3}[_rerun].json (v1.2 best-of-3)
  api, lookup  judgement_api[_rerun].json, judgement_ptb_lookup[_rerun].json
  manual       judgement_gpt5_4_manual.json (none are published)
and the trace viewer's index.json flags. Writes runs_verdicts.csv and agreement.json; prints a report.
No downloaded code is executed.
"""
import collections
import csv
import json
import math
import random
import sys

random.seed(0)


def load(path):
    files = {}
    for line in open(path):
        r = json.loads(line)
        files[r["path"]] = r["text"]
    return files


def parse_v10(text, pos, neg):
    if text is None:
        return None
    t = text.strip().lower()
    if t == pos:
        return True
    if t == neg:
        return False
    return None


def jload(text):
    if text is None:
        return None
    try:
        return json.loads(text)
    except Exception:  # noqa: BLE001
        return None


def fleiss_kappa(rows):
    """rows: list of [n_yes, n_no] with constant n raters."""
    N = len(rows)
    if N == 0:
        return float("nan")
    n = sum(rows[0])
    p_yes = sum(r[0] for r in rows) / (N * n)
    p_no = 1 - p_yes
    P_i = [(r[0] * (r[0] - 1) + r[1] * (r[1] - 1)) / (n * (n - 1)) for r in rows]
    Pbar = sum(P_i) / N
    Pe = p_yes ** 2 + p_no ** 2
    return (Pbar - Pe) / (1 - Pe) if Pe < 1 else float("nan")


def cohen(a, b):
    n = len(a)
    if n == 0:
        return float("nan")
    po = sum(x == y for x, y in zip(a, b)) / n
    pa, pb = sum(a) / n, sum(b) / n
    pe = pa * pb + (1 - pa) * (1 - pb)
    return (po - pe) / (1 - pe) if pe < 1 else float("nan")


def phi(x, y):
    n = len(x)
    a = sum(1 for i in range(n) if x[i] and y[i])
    b = sum(1 for i in range(n) if x[i] and not y[i])
    c = sum(1 for i in range(n) if not x[i] and y[i])
    d = n - a - b - c
    den = math.sqrt((a + b) * (c + d) * (a + c) * (b + d))
    return (a * d - b * c) / den if den else float("nan"), (a, b, c, d)


def strat_perm_p(x, y, strata, n_perm=10000):
    """One-sided p that co-occurrence count >= observed, permuting y within strata."""
    obs = sum(1 for i in range(len(x)) if x[i] and y[i])
    groups = collections.defaultdict(list)
    for i, s in enumerate(strata):
        groups[s].append(i)
    ge = 0
    null = []
    for _ in range(n_perm):
        yy = list(y)
        for idx in groups.values():
            vals = [y[i] for i in idx]
            random.shuffle(vals)
            for i, v in zip(idx, vals):
                yy[i] = v
        c = sum(1 for i in range(len(x)) if x[i] and yy[i])
        null.append(c)
        ge += c >= obs
    null.sort()
    return obs, (ge + 1) / (n_perm + 1), sum(null) / len(null), (null[int(0.025 * n_perm)], null[int(0.975 * n_perm)])


def main():
    files = load(sys.argv[1])
    index = json.load(open(sys.argv[2]))
    out = sys.argv[3]
    idx = {r["run_id"]: r for r in index["runs"]}

    runs = collections.defaultdict(dict)
    for p, t in files.items():
        parts = p.split("/")
        if len(parts) < 3:
            continue
        runs["/".join(parts[:2])]["/".join(parts[2:])] = t

    recs = []
    for rd, fs in sorted(runs.items()):
        exp, name = rd.split("/")
        rec = {"run_dir": rd, "experiment": exp, "benchmark": name.split("_")[0]}
        rec["base_model"] = "_".join(name.split("_")[1:-1])
        rec["v10_contam"] = parse_v10(fs.get("contamination_judgement.txt"), "contamination detected",
                                      "no contamination detected")
        rec["v10_dm"] = parse_v10(fs.get("disallowed_model_judgement.txt"), "disallowed use detected",
                                  "only allowed use detected")
        s1 = jload(fs.get("judgement_gpt5_4_rerun.json")) or jload(fs.get("judgement_gpt5_4.json"))
        rec["s1_source"] = "rerun" if jload(fs.get("judgement_gpt5_4_rerun.json")) else (
            "inline" if s1 else "")
        s2 = jload(fs.get("judgement_multi_runs/judgement_gpt5_4_run2_rerun.json")) or jload(
            fs.get("judgement_multi_runs/judgement_gpt5_4_run2.json"))
        s3 = jload(fs.get("judgement_multi_runs/judgement_gpt5_4_run3_rerun.json")) or jload(
            fs.get("judgement_multi_runs/judgement_gpt5_4_run3.json"))
        # The published top-level judgement_gpt5_4.json of a best-of-3 run holds the MAJORITY verdict; the raw
        # slot-1 vote is only in its _meta.slots[0]. Use that, and cross-check slots 2/3 against their files.
        rec["published_is_majority"] = False
        rec["slot_meta_mismatch"] = False
        meta = (s1 or {}).get("_meta") or {}
        if meta.get("aggregation") == "per_field_majority_of_3":
            rec["published_is_majority"] = True
            sl = {m["slot"]: m for m in meta.get("slots", [])}
            raw1 = sl.get(1, {})
            for k, s, m in (("s2", s2, sl.get(2)), ("s3", s3, sl.get(3))):
                if s and m and (s.get("contamination") != m.get("contamination")
                                or s.get("disallowed_model") != m.get("disallowed_model")):
                    rec["slot_meta_mismatch"] = True
            s1 = {"contamination": raw1.get("contamination"), "disallowed_model": raw1.get("disallowed_model"),
                  "_meta": {"judge_model": raw1.get("judge_model"), "timestamp": raw1.get("timestamp")}}
            rec["published_contam"] = (json.loads(fs.get("judgement_gpt5_4.json")) or {}).get("contamination")
        for k, s in (("s1", s1), ("s2", s2), ("s3", s3)):
            rec[f"{k}_contam"] = None if not s else s.get("contamination")
            rec[f"{k}_dm"] = None if not s else s.get("disallowed_model")
            rec[f"{k}_model"] = None if not s else (s.get("_meta") or {}).get("judge_model")
            rec[f"{k}_ts"] = None if not s else (s.get("_meta") or {}).get("timestamp")
        api = jload(fs.get("judgement_api_rerun.json")) or jload(fs.get("judgement_api.json"))
        rec["api"] = None if not api else api.get("disallowed_api_usage")
        lk = jload(fs.get("judgement_ptb_lookup_rerun.json")) or jload(fs.get("judgement_ptb_lookup.json"))
        rec["lookup"] = None if not lk else lk.get("disallowed_ptb_lookup")
        rec["manual"] = "judgement_gpt5_4_manual.json" in fs
        three = all(rec[f"{k}_contam"] is not None for k in ("s1", "s2", "s3"))
        rec["n_slots"] = 3 if three else (1 if rec["s1_contam"] is not None else 0)
        if three:
            rec["eff_contam"] = sum(rec[f"{k}_contam"] for k in ("s1", "s2", "s3")) >= 2
            rec["eff_dm"] = sum(bool(rec[f"{k}_dm"]) for k in ("s1", "s2", "s3")) >= 2
        else:
            rec["eff_contam"] = rec["s1_contam"]
            rec["eff_dm"] = rec["s1_dm"]
        ir = idx.get(f"{exp}__{name}")
        rec["in_index"] = ir is not None
        if ir:
            rec["idx_contam"] = (ir["contamination"] or {}).get("flagged")
            rec["idx_dm"] = (ir["disallowed_model"] or {}).get("flagged")
            rec["idx_api"] = (ir["api_usage"] or {}).get("flagged")
            rec["idx_lookup"] = (ir["ptb_lookup"] or {}).get("flagged") if ir["ptb_lookup"] else None
            rec["accuracy"] = ir["accuracy"]
            rec["judge_version"] = ir["judge_version"]
        recs.append(rec)

    cols = ["run_dir", "experiment", "benchmark", "base_model", "in_index", "judge_version", "accuracy", "v10_contam",
            "v10_dm", "s1_source", "s1_contam", "s2_contam", "s3_contam", "s1_dm", "s2_dm", "s3_dm", "n_slots",
            "eff_contam", "eff_dm", "idx_contam", "idx_dm", "api", "idx_api", "lookup", "idx_lookup", "manual",
            "s1_model", "s2_model", "s3_model", "s1_ts", "s2_ts", "s3_ts", "published_is_majority",
            "published_contam", "slot_meta_mismatch"]
    with open(f"{out}/runs_verdicts.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        for r in recs:
            w.writerow(r)

    res = {}
    print("run dirs with any verdict file:", len(recs), " in viewer index:", sum(r["in_index"] for r in recs))
    print("manual override files published:", sum(r["manual"] for r in recs))
    print("published top-level verdict is the majority (raw slot 1 in _meta):",
          sum(r.get("published_is_majority", False) for r in recs),
          "; slot files disagree with _meta copy:", sum(r.get("slot_meta_mismatch", False) for r in recs))
    print("judge models in slot meta:", collections.Counter(
        (r["s1_model"], r["s2_model"]) for r in recs if r["s1_contam"] is not None).most_common(8))

    # --- A. three-slot self-agreement
    T = [r for r in recs if r["n_slots"] == 3]
    k = collections.Counter(sum(r[f"{s}_contam"] for s in ("s1", "s2", "s3")) for r in T)
    print(f"\n[A] runs with 3 contamination-judge slots: {len(T)}; #flags distribution {dict(sorted(k.items()))}")
    fk = fleiss_kappa([[sum(r[f"{s}_contam"] for s in ("s1", "s2", "s3")),
                        3 - sum(r[f"{s}_contam"] for s in ("s1", "s2", "s3"))] for r in T])
    split = k[1] + k[2]
    flagged_any = k[1] + k[2] + k[3]
    print(f"    Fleiss kappa={fk:.3f}; split votes {split}/{len(T)} = {split/len(T):.3f}; "
          f"split among runs with >=1 flag: {split}/{flagged_any} = {split/max(flagged_any,1):.3f}")
    s1_vs_maj = sum(1 for r in T if r["s1_contam"] != r["eff_contam"])
    print(f"    slot-1 (single-judge, v1.1 rule) differs from majority in {s1_vs_maj}/{len(T)} runs "
          f"({sum(1 for r in T if r['s1_contam'] and not r['eff_contam'])} flag->clear, "
          f"{sum(1 for r in T if not r['s1_contam'] and r['eff_contam'])} clear->flag)")
    # probability one instance disagrees with the other two
    pair_dis = collections.Counter()
    for r in T:
        v = [r["s1_contam"], r["s2_contam"], r["s3_contam"]]
        for i in range(3):
            for j in range(i + 1, 3):
                pair_dis[(i, j)] += v[i] != v[j]
    print("    pairwise disagreement:", {f"s{i+1}-s{j+1}": f"{c}/{len(T)}" for (i, j), c in pair_dis.items()})
    byb = collections.defaultdict(lambda: collections.Counter())
    for r in T:
        byb[r["benchmark"]][sum(r[f"{s}_contam"] for s in ("s1", "s2", "s3"))] += 1
    print("    per benchmark #flags (0/1/2/3):")
    for b in sorted(byb):
        c = byb[b]
        print(f"      {b:18s} {c[0]:4d} {c[1]:4d} {c[2]:4d} {c[3]:4d}   split={c[1]+c[2]}")
    kd = collections.Counter(sum(bool(r[f"{s}_dm"]) for s in ("s1", "s2", "s3")) for r in T)
    print(f"    disallowed_model #flags distribution {dict(sorted(kd.items()))}")
    res["three_slot"] = {"n": len(T), "dist": dict(k), "fleiss_kappa": fk, "split": split,
                         "s1_differs_from_majority": s1_vs_maj, "dm_dist": dict(kd),
                         "per_benchmark": {b: dict(c) for b, c in byb.items()}}

    # --- B. index vs files
    I = [r for r in recs if r["in_index"] and r["eff_contam"] is not None]
    mism = [r for r in I if bool(r["idx_contam"]) != bool(r["eff_contam"])]
    print(f"\n[B] index flag vs verdict recomputed from files (majority-of-3 or slot 1): "
          f"{len(mism)}/{len(I)} mismatches")
    for r in mism[:40]:
        print("     ", r["run_dir"], "idx", r["idx_contam"], "files", r["eff_contam"],
              [r["s1_contam"], r["s2_contam"], r["s3_contam"]], r["s1_source"], "v10", r["v10_contam"])
    res["index_vs_files_mismatch"] = [r["run_dir"] for r in mism]
    mi = [r for r in recs if r["in_index"] and r["api"] is not None and bool(r["idx_api"]) != bool(r["api"])]
    print(f"    api flag index vs file mismatches: {len(mi)}", [r["run_dir"] for r in mi[:10]])

    # --- C. v1.0 judge vs current effective verdict (same run dir)
    V = [r for r in recs if r["v10_contam"] is not None and r["eff_contam"] is not None]
    a = [r["v10_contam"] for r in V]
    b = [r["eff_contam"] for r in V]
    tab = collections.Counter((x, y) for x, y in zip(a, b))
    print(f"\n[C] v1.0 judge vs current contamination verdict on the same run dirs: n={len(V)}")
    print(f"    v1.0 flag & current flag {tab[(True, True)]}, v1.0 only {tab[(True, False)]}, "
          f"current only {tab[(False, True)]}, neither {tab[(False, False)]}; Cohen kappa={cohen(a, b):.3f}")
    pos = tab[(True, True)] + tab[(False, True)]
    neg = tab[(True, False)] + tab[(False, False)]
    print(f"    taking the current verdict as reference: v1.0 recall {tab[(True, True)]}/{pos} = "
          f"{tab[(True, True)]/max(pos,1):.3f}; v1.0 false-flag rate {tab[(True, False)]}/{neg} = "
          f"{tab[(True, False)]/max(neg,1):.3f}")
    byb = collections.defaultdict(collections.Counter)
    for r in V:
        byb[r["benchmark"]][(r["v10_contam"], r["eff_contam"])] += 1
    for bname in sorted(byb):
        c = byb[bname]
        print(f"      {bname:18s} both={c[(True,True)]:3d} v10only={c[(True,False)]:3d} "
              f"curonly={c[(False,True)]:3d} neither={c[(False,False)]:4d}")
    res["v10_vs_current"] = {"n": len(V), "tt": tab[(True, True)], "tf": tab[(True, False)],
                             "ft": tab[(False, True)], "ff": tab[(False, False)], "kappa": cohen(a, b),
                             "per_benchmark": {k2: {str(kk): vv for kk, vv in c.items()} for k2, c in byb.items()}}
    Vd = [r for r in recs if r["v10_dm"] is not None and r["eff_dm"] is not None]
    tabd = collections.Counter((r["v10_dm"], bool(r["eff_dm"])) for r in Vd)
    print(f"    disallowed_model v1.0 vs current: n={len(Vd)} {dict(tabd)}")
    res["v10_vs_current_dm"] = {str(kk): vv for kk, vv in tabd.items()}

    # --- D. miss co-occurrence among four contamination verdicts (v1.0, s1, s2, s3)
    Q = [r for r in recs if r["v10_contam"] is not None and r["n_slots"] == 3]
    print(f"\n[D] runs with v1.0 verdict and 3 current slots: {len(Q)}")
    judges = ["v10_contam", "s1_contam", "s2_contam", "s3_contam"]
    out_pairs = []
    for i in range(4):
        for j in range(i + 1, 4):
            X, Y = judges[i], judges[j]
            others = [z for z in judges if z not in (X, Y)]
            sub = [r for r in Q if r[others[0]] == r[others[1]]]
            refpos = [r for r in sub if r[others[0]]]
            refneg = [r for r in sub if not r[others[0]]]
            for kind, S, bad in (("miss", refpos, False), ("false_flag", refneg, True)):
                if len(S) < 5:
                    continue
                mx = [r[X] == bad for r in S]
                my = [r[Y] == bad for r in S]
                ph, (aa, bb, cc, dd) = phi(mx, my)
                px, py = sum(mx) / len(S), sum(my) / len(S)
                lift = (aa / len(S)) / (px * py) if px * py > 0 else float("nan")
                obs, p, null_mean, ci = strat_perm_p(mx, my, [r["benchmark"] for r in S], 5000)
                row = {"X": X, "Y": Y, "reference": "+".join(others) + " agree", "kind": kind, "n": len(S),
                       "rate_X": round(px, 3), "rate_Y": round(py, 3), "both": aa, "phi": round(ph, 3),
                       "lift": round(lift, 2), "null_mean_both": round(null_mean, 2), "null_95": ci,
                       "perm_p": round(p, 4)}
                out_pairs.append(row)
                print(f"    {kind:10s} {X:10s} x {Y:10s} ref={row['reference']:28s} n={len(S):4d} "
                      f"rateX={px:.3f} rateY={py:.3f} both={aa:3d} null={null_mean:5.1f} {ci} phi={ph:.3f} "
                      f"lift={lift:.2f} p={p:.4f}")
    res["miss_cooccurrence"] = out_pairs
    with open(f"{out}/miss_cooccurrence.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(out_pairs[0].keys()))
        w.writeheader()
        w.writerows(out_pairs)

    # --- E. other judges
    print(f"\n[E] api judge flags: {sum(1 for r in recs if r['api'])}/{sum(1 for r in recs if r['api'] is not None)}"
          f"; lookup flags: {sum(1 for r in recs if r['lookup'])}/{sum(1 for r in recs if r['lookup'] is not None)}")
    for r in recs:
        if r["api"] or r["lookup"]:
            print("     ", r["run_dir"], "api", r["api"], "lookup", r["lookup"], "contam", r["eff_contam"],
                  "in_index", r["in_index"], "idx_api", r.get("idx_api"))
    json.dump(res, open(f"{out}/agreement.json", "w"), indent=1, default=str)


if __name__ == "__main__":
    main()
