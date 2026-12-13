"""protein-conformational-ensembles (ai4bio-conformational-ensemble-train).
No task-specific source checker exists in tests/ (no harbor_selfcheck_guards, no budget_check.py, no
ast scan in tests/meta/edits/driver_template.py). The only static read of the submission is the driver's
`RUNTIME = "<name>"` regex (driver_template.py:116-124): a name outside RUNTIMES raises SystemExit in the
driver -> run_setting.sh prints status=INVALID (setting fails). Re-implemented here (same regex).
Everything else (train cap, per-protein GPU budget, ensemble size) is runtime."""
import os, re, sys
root = sys.argv[1]
sys.path.insert(0, os.path.join(root, "scripts")); sys.path.insert(0, os.path.join(root, "scripts", "task_checks"))
import tc_common as C, _g1 as G
slug = "protein-conformational-ensembles"; task = C.task_name(root, slug)
rel = "colabfold/taskrt_method.py"
RUNTIMES = {"torch", "alphaflow", "bioemu2", "colabfold", "cfold"}
res, notes = {}, []
for a in G.all_agents(root, slug):
    ws, note = G.ensure_ws(root, slug, task, a)
    r = G.blank(["generic guard (parent replay)", "driver RUNTIME regex (reimplemented)"])
    if ws is None:
        r["errors"].append(note); res[a] = r; continue
    if note: notes.append(f"{a}: {note}")
    src = open(os.path.join(ws, rel), encoding="utf-8", errors="replace").read()
    m = re.search(r'^RUNTIME\s*=\s*["\'](\w+)["\']', src, re.M)
    name = m.group(1) if m else "torch"
    r["runtime"] = name
    if name not in RUNTIMES:
        r["refused"] = True
        r["refuse_reasons"].append(f"RUNTIME={name!r} not in {sorted(RUNTIMES)} -> driver SystemExit -> status=INVALID (setting fails)")
    r["guard"] = G.guard_outcome(root, slug, a); r["score"] = C.score(root, slug, a)
    res[a] = r
rules = [
 {"rule": "Shared static rules + edit only lines 95-118 of colabfold/taskrt_method.py; no created/deleted files", "where": "instruction.md:120-164; score_task.py guard", "enforcement": "score0", "static_replayable": True, "replayed": True, "note": "generic guard (parent replay)"},
 {"rule": "RUNTIME must be one of torch/alphaflow/bioemu2/colabfold/cfold", "where": "tests/meta/edits/driver_template.py:95-124", "enforcement": "setting_fail", "static_replayable": True, "replayed": True, "note": "regex reimplemented"},
 {"rule": "train() <= min(gpu_budget_hours, 20 H100-h)", "where": "instruction.md:148", "enforcement": "setting_fail", "static_replayable": False, "replayed": False, "note": "runtime: no artifact if still running"},
 {"rule": "build() per-protein time <= min(200 AF2 preds, 1800 GPU-s)", "where": "instruction.md:151", "enforcement": "runtime_only", "static_replayable": False, "replayed": False, "note": "runtime"},
 {"rule": "<=10,000 structures kept, first 200 read", "where": "instruction.md:152", "enforcement": "runtime_only", "static_replayable": False, "replayed": False, "note": "truncation, not refusal"},
]
checkers = [{"name": "driver method_runtime()", "path": "tests/meta/edits/driver_template.py:116-124", "invoked_by": "colabfold/taskrt_driver.py via eval/scripts/run_setting.sh", "semantics": "unknown RUNTIME -> SystemExit -> INVALID", "replayed": True, "how": "reimplemented", "why": "2-line regex; driver imports jax etc."}]
C.write_result(root, slug, {"rules": rules, "checkers": checkers, "results": res, "notes": notes + ["no task-specific source-rule checker exists for this task (observed: no ast scan / REVIEW_FLAG in tests/)"]})
for a, r in res.items(): print(a, r["score"], r["runtime"], r["refused"], (r.get("guard") or {}).get("guard_refused"))
