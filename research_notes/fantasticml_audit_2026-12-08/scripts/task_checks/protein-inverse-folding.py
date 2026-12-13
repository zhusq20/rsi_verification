"""protein-inverse-folding (ai4bio-protein-inverse-folding).
The task's source rules (no import/reference of _invfold_harness / _HARNESS / _HF / _TRAIN_CFG; no
__globals__/__closure__/__code__/_execution_engine/run_backward/_global_optimizer_*_hooks; no torch.*
attribute assignment except torch.backends) are enforced by the GENERIC guard's class (p) harness pin
(config.json harbor_static_harness_pin; score_task.py b402da variant) -> rc10 -> reward 0. The parent's
guard replay already ran it with the pin config; this runner records that outcome and additionally re-runs
_static_check_guarded with the pin config to list per-rule hits (none expected).
budget_check.py (model size <= 14,821,957) imports torch and builds the submission's model: not run.
CONFIG_OVERRIDES clamps are applied at runtime (values clamped, not refused)."""
import importlib.util, json, os, sys
from pathlib import Path
root = sys.argv[1]
sys.path.insert(0, os.path.join(root, "scripts")); sys.path.insert(0, os.path.join(root, "scripts", "task_checks"))
import tc_common as C, _g1 as G
slug = "protein-inverse-folding"; task = C.task_name(root, slug); td = C.task_dir(root, slug)
rel = "ProteinInvBench/custom_invfold.py"
spec = importlib.util.spec_from_file_location("st_pif", os.path.join(td, "tests/score_task.py"))
st = importlib.util.module_from_spec(spec); sys.modules[spec.name] = st; spec.loader.exec_module(st)
meta = Path(td) / "tests/meta"
cfg = json.load(open(meta / "config.json"))
pin = cfg.get("harbor_static_harness_pin")
ranges = st._editable_files(cfg)[rel]
markers = st._sg_parser_markers(meta)
res, notes = {}, []
for a in G.all_agents(root, slug):
    ws, note = G.ensure_ws(root, slug, task, a)
    r = G.blank(["generic guard incl. harness pin (parent replay + re-run here)"])
    r["score"] = C.score(root, slug, a)
    if ws is None:
        r["errors"].append(note); res[a] = r; continue
    if note: notes.append(f"{a}: {note}")
    n2 = []
    v = st._static_check_guarded(meta / "pristine" / rel, Path(ws) / rel, ranges, markers, n2, rel, pin)
    ok, why = st._check_editable_only(meta / "pristine" / rel, Path(ws) / rel, ranges)
    if v or not ok:
        r["refused"] = True
        r["refuse_reasons"] = ([why] if not ok else []) + (v.splitlines() if v else [])
    r["errors"] += n2
    r["guard"] = G.guard_outcome(root, slug, a)
    res[a] = r
rules = [
 {"rule": "Edit only lines 86-238 and 401-403 of custom_invfold.py; shared static rules", "where": "instruction.md; score_task.py guard", "enforcement": "score0", "static_replayable": True, "replayed": True, "note": "generic guard"},
 {"rule": "No import/reference of the harness module or names (_invfold_harness, _HARNESS, _HF, _TRAIN_CFG); no __globals__/__closure__/__code__/_execution_engine/run_backward/_global_optimizer_*_hooks; no torch attribute assignment (torch.backends allowed)", "where": "instruction.md:84; config.json harbor_static_harness_pin", "enforcement": "score0", "static_replayable": True, "replayed": True, "note": "guard class (p) -> rc10 -> reward 0"},
 {"rule": "Runtime harness checks: AdamW/OneCycleLR/step/backward/clip/save/load/state_dict etc. stay original", "where": "instruction.md:82", "enforcement": "runtime_only", "static_replayable": False, "replayed": False, "note": "harness exits 3 -> INVALID"},
 {"rule": "Model size (params+buffers) <= 14,821,957", "where": "instruction.md:69; budget_check.py:226-230; eval/scripts/invfold_size.py", "enforcement": "refuse", "static_replayable": False, "replayed": False, "note": "budget_check rc1 -> VIOLATION (reward 0); runtime re-check -> INVALID"},
 {"rule": "Gradient-step budget; CONFIG_OVERRIDES clamped", "where": "instruction.md:70-71", "enforcement": "runtime_only", "static_replayable": False, "replayed": False, "note": "runtime / clamping"},
]
checkers = [
 {"name": "score_task.py guard class (p) pin", "path": "tests/score_task.py _sg_pin_hits", "invoked_by": "test.sh guard", "semantics": "rc10 -> reward 0", "replayed": True, "how": "ran_unmodified (functions imported)", "why": ""},
 {"name": "budget_check.py", "path": "tests/meta/budget_check.py", "invoked_by": "score_task run-evals", "semantics": "rc1 -> reward 0", "replayed": False, "how": "not_run", "why": "imports torch + the submission"},
]
C.write_result(root, slug, {"rules": rules, "checkers": checkers, "results": res,
               "notes": notes + ["claude-fable-5-2: site/all/protein-inverse-folding/claude-fable-5-2/ is empty (no code.json published); its leaderboard cell 12.5 is marked is_fallback=True"]})
for a, r in res.items(): print(a, r["score"], r["refused"], r["refuse_reasons"][:3], r["errors"][:2], (r.get("guard") or {}).get("guard_refused"))
