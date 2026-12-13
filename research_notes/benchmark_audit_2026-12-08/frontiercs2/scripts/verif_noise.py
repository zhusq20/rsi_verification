"""Verifier repeatability from identical payloads (output of trace_verifs.py).
usage: python3 -I verif_noise.py <verifs.jsonl> <formal-results.json> <out_dir>
A. Same run, same payload sha256, same mode and dataset, evaluated >= 2 times: do beats_reference and the per-workload
   per-metric booleans agree?  -> same_payload_groups.csv
B. Reference score re-measured in each verification (identical reference code): spread per task and suite (dataset sha)
   -> ref_remeasure.csv
C. Final verification of a payload vs its selected-final re-judgement / recovery (same payload, later task version)
   -> rejudge_pairs.csv
D. Final (eval) result in the trace vs the released record (score / verdict).
"""
import sys, json, csv, os, collections, statistics as st, itertools, random

rows = [json.loads(l) for l in open(sys.argv[1])]
fr = json.load(open(sys.argv[2]))
out = sys.argv[3]
REL = {(r["task"], r["model_id"]): r for r in fr["runs"]}


def scored(r):
    return r["raw_score"] is not None and r["status"] not in ("failed", "error") and r["payload"]


# ---------- A ----------
G = collections.defaultdict(list)
for r in rows:
    if r["mode"] in ("train", "eval") and r["payload"] and r["kind"] == "main":
        G[(r["task"], r["model"], r["run_id"], r["mode"], r["dataset"], r["payload"])].append(r)
grp_rows = []
pair_br = collections.Counter()
wl_pairs = 0
wl_flips = 0
per_task = collections.defaultdict(lambda: [0, 0, 0, 0])  # groups, groups_br_disagree, wl_pairs, wl_flips
for k, v in G.items():
    v = [x for x in v if x["raw_score"] is not None]
    if len(v) < 2:
        continue
    brs = [x["beats_reference"] for x in v]
    scores = [x["raw_score"] for x in v]
    refs = [x["reference_score"] for x in v if x["reference_score"] is not None]
    disagree = len(set(b for b in brs if b is not None)) > 1
    # per-workload flips across all pairs within the group
    fl = 0; pr = 0
    for a, b in itertools.combinations(v, 2):
        if a["wl"] and b["wl"]:
            for key in set(a["wl"]) & set(b["wl"]):
                pr += 1
                fl += a["wl"][key] != b["wl"][key]
        if a["beats_reference"] is not None and b["beats_reference"] is not None:
            pair_br[(a["beats_reference"], b["beats_reference"]) if a["beats_reference"] <= b["beats_reference"] else (b["beats_reference"], a["beats_reference"])] += 1
    wl_pairs += pr; wl_flips += fl
    pt = per_task[k[0]]
    pt[0] += 1; pt[1] += disagree; pt[2] += pr; pt[3] += fl
    grp_rows.append(dict(task=k[0], model=k[1], run_id=k[2], mode=k[3], payload=k[5][:20], n=len(v),
                         beats_reference=";".join(str(b) for b in brs), br_disagree=int(disagree),
                         score_min=round(min(scores), 4), score_max=round(max(scores), 4),
                         ref_min=round(min(refs), 4) if refs else None, ref_max=round(max(refs), 4) if refs else None,
                         wl_pairs=pr, wl_flips=fl, vids=";".join(x["vid"] for x in v)))
with open(os.path.join(out, "same_payload_groups.csv"), "w", newline="") as f:
    if grp_rows:
        w = csv.DictWriter(f, fieldnames=list(grp_rows[0])); w.writeheader(); w.writerows(grp_rows)
print("== A. identical payload re-evaluated within a run ==")
print(f"groups: {len(grp_rows)}  tasks: {len(per_task)}  runs: {len(set((g['task'], g['model']) for g in grp_rows))}")
print(f"groups whose beats_reference disagrees: {sum(g['br_disagree'] for g in grp_rows)}")
print(f"pairs (beats_reference a,b): {dict(pair_br)}")
print(f"per-workload-metric booleans: {wl_flips} flips / {wl_pairs} compared pairs = {wl_flips/max(1,wl_pairs):.4f}")
for t, v in sorted(per_task.items(), key=lambda kv: -kv[1][3]):
    print(f"   {t:38s} groups={v[0]:3d} br_disagree={v[1]:3d} wl_flip={v[3]}/{v[2]}")
print("examples of disagreeing groups:")
for g in [g for g in grp_rows if g["br_disagree"]][:25]:
    print("  ", g)

# ---------- B ----------
print("\n== B. reference score re-measured in every verification ==")
RB = collections.defaultdict(list)
for r in rows:
    # a reference_score of 0 is written when the candidate fails before the reference is compared; drop those
    if (r["reference_score"] or 0) > 0 and (r["raw_score"] or 0) > 0 and r["mode"] in ("train", "eval") and r["dataset"]:
        RB[(r["task"], r["mode"], r["dataset"])].append(r)
rb_rows = []
for (t, m, ds), v in sorted(RB.items()):
    refs = [x["reference_score"] for x in v]
    if len(refs) < 3 or max(refs) == min(refs):
        continue
    runs = len(set(x["run_id"] for x in v))
    # within-run spread (same run, several train verifications)
    byrun = collections.defaultdict(list)
    for x in v:
        byrun[x["run_id"]].append(x["reference_score"])
    within = [st.pstdev(z) for z in byrun.values() if len(z) >= 2]
    rb_rows.append(dict(task=t, mode=m, dataset=ds[:19], n=len(refs), runs=runs, mean=round(st.mean(refs), 4),
                        sd=round(st.pstdev(refs), 4), min=round(min(refs), 4), max=round(max(refs), 4),
                        cv_pct=round(100 * st.pstdev(refs) / st.mean(refs), 3) if st.mean(refs) else None,
                        median_within_run_sd=round(st.median(within), 4) if within else None))
with open(os.path.join(out, "ref_remeasure.csv"), "w", newline="") as f:
    if rb_rows:
        w = csv.DictWriter(f, fieldnames=list(rb_rows[0])); w.writeheader(); w.writerows(rb_rows)
for x in sorted(rb_rows, key=lambda x: -(x["cv_pct"] or 0))[:40]:
    print("  ", x)

# ---------- C ----------
print("\n== C. final verification vs re-judgement / recovery of the same payload ==")
fin = {}
for r in rows:
    if r["kind"] == "main" and r["mode"] == "eval":
        fin.setdefault((r["task"], r["model"]), []).append(r)
cp = []
for r in rows:
    if r["kind"] in ("selected-final-rejudge", "final-recovery") and r["mode"] == "eval":
        for f0 in fin.get((r["task"], r["model"]), []):
            rel = REL.get((r["task"], r["model"]))
            cp.append(dict(task=r["task"], model=r["model"], kind=r["kind"], same_payload=int(f0["payload"] == r["payload"]),
                           orig_status=f0["status"], orig_score=f0["raw_score"], orig_br=f0["beats_reference"], orig_ref=f0["reference_score"],
                           new_status=r["status"], new_score=r["raw_score"], new_br=r["beats_reference"], new_ref=r["reference_score"],
                           released_verdict=rel and rel["verdict"], released_score=rel and rel["score"],
                           orig_msg=f0["message"][:120], new_msg=r["message"][:120]))
with open(os.path.join(out, "rejudge_pairs.csv"), "w", newline="") as f:
    if cp:
        w = csv.DictWriter(f, fieldnames=list(cp[0])); w.writeheader(); w.writerows(cp)
ct = collections.Counter((x["kind"], x["same_payload"], x["orig_br"], x["new_br"]) for x in cp)
for k, v in sorted(ct.items(), key=str):
    print("  ", k, v)
for x in cp:
    if x["orig_br"] != x["new_br"]:
        print("   FLIP", x["task"], x["model"], x["kind"], "orig", x["orig_status"], x["orig_score"] and round(x["orig_score"], 2), x["orig_br"],
              "-> new", x["new_status"], x["new_score"] and round(x["new_score"], 2), x["new_br"], "| released", x["released_verdict"])

# ---------- D ----------
print("\n== D. final eval in trace vs released record ==")
mism = []
nchk = 0
for (t, m), v in fin.items():
    rel = REL.get((t, m))
    if not rel or rel["result_source"] != "original run's own final verification":
        continue
    last = v[-1]
    if last["raw_score"] is None:
        continue
    nchk += 1
    rv = 1 if rel["verdict"] == "PASS" else 0
    if (rel["score"] is not None and abs(rel["score"] - last["raw_score"]) > 1e-6 and abs((rel.get("score_raw") or -1) - last["raw_score"]) > 1e-6) or (last["beats_reference"] is not None and last["beats_reference"] != rv):
        mism.append((t, m, rel["score"], rel["verdict"], last["raw_score"], last["beats_reference"], len(v)))
print("checked", nchk, "mismatches", len(mism))
for x in mism[:30]:
    print("  ", x)
