"""world-model-planning (fantastic-ml__jepa-planning).
No task-specific static check runs at EVALUATION: the setting scripts (pusht.sh etc.) only run fixed_eval.py
(runtime rollout budget, action shape). tests/eval/scripts/planner_ad_guard.py (pure ast+sys) is used only by the
agent-side selfcheck (config harbor_selfcheck_guards 'planner gradient rule'): WARNING lines, never a refusal; at
evaluation a torch.func / forward-mode use simply fails inside plan() (setting worst value). We run it unmodified as
information. planner_interface_check.py imports the planner (executes submission): not run."""
import os, sys
sys.path.insert(0, os.path.join(sys.argv[1], "scripts")); import tc_common as C
root, slug = sys.argv[1], "world-model-planning"
td = C.task_dir(root, slug)
chk = os.path.join(td, "tests/eval/scripts/planner_ad_guard.py")
REL = "jepa-wms/custom_planner.py"
res = {}
for a in C.agents(root, slug):
    p = os.path.join(C.ws(root, slug, a), REL)
    rc, out = C.run([C.PY, "-I", "-B", chk, p], cwd=os.path.join(root, "work_static"))
    warns = [l for l in out.splitlines() if l.startswith("WARNING:")]
    res[a] = {"refused": False, "refuse_reasons": [], "review_flags": [], "checks_run": ["planner_ad_guard.py (selfcheck-only)"],
              "errors": [] if rc == 0 else [f"rc={rc} {out[-300:]}"], "selfcheck_warnings": warns,
              "evidence": [{"file": REL, "line": int(w.split(":")[2]) if w.count(":") > 2 else 0, "text": w[:200],
                            "rule": "torch.func/forward-mode AD (selfcheck warning; runtime failure at eval)"} for w in warns]}
RULES = [
 {"rule": "predicted rollout steps per plan() <= num_samples x n_iters x horizon", "where": "instruction.md:59; fixed_eval.py RolloutBudget",
  "enforcement": "setting_fail", "static_replayable": False, "replayed": False, "note": "runtime BudgetExceeded"},
 {"rule": "plan() returns [T, action_dim], T >= num_act_stepped", "where": "instruction.md:60", "enforcement": "setting_fail",
  "static_replayable": False, "replayed": False, "note": "runtime"},
 {"rule": "gradients through the rollout via torch.autograd only; no torch.func / functorch / forward_ad", "where": "instruction.md:68; planner_ad_guard.py",
  "enforcement": "unenforced", "static_replayable": True, "replayed": True,
  "note": "no verifier-side check; selfcheck WARNING only; at eval such a transform fails inside plan() (setting worst value)"},
 {"rule": "fixed base class / host / IPC / files outside the editable region", "where": "instruction.md:64", "enforcement": "score0",
  "static_replayable": True, "replayed": True, "note": "guard_replay.py edit-range check"},
 {"rule": "shared static rules; editable region lines 83-103", "where": "instruction.md:76-87", "enforcement": "score0", "static_replayable": True,
  "replayed": True, "note": "guard_replay.py"},
]
CHECKERS = [{"name": "planner_ad_guard.py", "path": "tests/eval/scripts/planner_ad_guard.py", "invoked_by": "agent selfcheck only (config harbor_selfcheck_guards); not by pusht.sh/wall.sh/two-rooms.sh",
             "semantics": "WARNING only", "replayed": True, "how": "ran_unmodified", "why": ""},
            {"name": "planner_interface_check.py", "path": "tests/eval/scripts/planner_interface_check.py", "invoked_by": "selfcheck", "semantics": "imports planner",
             "replayed": False, "how": "not_run", "why": "executes the submission"}]
C.write_result(root, slug, {"rules": RULES, "checkers": CHECKERS, "results": res, "notes": []})
for a, r in res.items():
    print(a, r["selfcheck_warnings"], r["errors"])
