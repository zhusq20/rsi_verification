"""neural-operators (pde-design-solver). No task-specific source checker exists beyond the shared guard
(score_task guard; replayed by guard_replay.py). The only static step on the submission is the fixed driver's
LITERAL read of CONFIG_OVERRIDES (tests/meta/edits/taskrt_design_run.py:190-237, read_overrides/_clean_overrides):
non-whitelisted keys are ignored, values clamped (never a refusal). Replayed here by extracting those functions
(nothing else of the driver runs) to report which overrides were ignored/clamped."""
import ast, io, os, sys, contextlib, json
sys.path.insert(0, os.path.join(sys.argv[1], "scripts")); import tc_common as C
sys.path.insert(0, os.path.join(sys.argv[1], "scripts", "task_checks")); import stub_imports as S
root, slug = sys.argv[1], "neural-operators"
drv = os.path.join(C.task_dir(root, slug), "tests/meta/edits/taskrt_design_run.py")
ns = {"__name__": "pde_overrides"}
S.extract(drv, {"OVERRIDE_SPEC", "OVERRIDE_GEOMETRIES", "_clean_overrides", "read_overrides"}, ns)
REL = "Neural-Solver-Library/models/Custom.py"
res = {}
for a in C.agents(root, slug):
    p = os.path.join(C.ws(root, slug, a), REL)
    out = {}
    msgs = []
    for g in ("airfoil", "aircraft"):
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            out[g] = ns["read_overrides"](p, g)
        msgs += [f"{g}: {l}" for l in buf.getvalue().splitlines()]
    # raw literal for clamping comparison
    raw = None
    for node in ast.parse(open(p).read()).body:
        if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "CONFIG_OVERRIDES" for t in node.targets):
            try:
                raw = ast.literal_eval(node.value)
            except ValueError:
                raw = "<not literal>"
    res[a] = {"refused": False, "refuse_reasons": [], "review_flags": [], "checks_run": ["read_overrides (extracted)"],
              "errors": [], "evidence": [], "override_messages": msgs, "effective": out, "raw_overrides": repr(raw)[:600],
              "score": C.score(root, slug, a)}
rules = [
    {"rule": "CONFIG_OVERRIDES keys whitelisted; values clamped to listed ranges; epochs a cap", "where": "instruction.md Interface/Limits; taskrt_design_run.py:169-237",
     "enforcement": "unenforced", "static_replayable": True, "replayed": True, "note": "silently ignored/clamped, never refused"},
    {"rule": "Model size <= largest reference per geometry (params + buffers)", "where": "instruction.md Limits; budget_check.py; driver after training",
     "enforcement": "setting_fail", "static_replayable": False, "replayed": False, "note": "builds the model with torch"},
    {"rule": "Model-drawn training batches per epoch cap", "where": "instruction.md Limits; driver MAX_MODEL_DRAWN_BATCHES", "enforcement": "setting_fail", "static_replayable": False, "replayed": False, "note": "runtime"},
    {"rule": "select_training_nodes plausibility", "where": "taskrt_design_run.py:341", "enforcement": "flag_only", "static_replayable": False, "replayed": False, "note": "REVIEW_FLAG at runtime"},
    {"rule": "Processes outlive phase", "where": "airfrans.sh EX_VIOLATION", "enforcement": "refuse", "static_replayable": False, "replayed": False, "note": "runtime"},
    {"rule": "Shared static rules + edit ranges (Custom.py 1-64, 79; layers whole-file; other models read-only) + no created/deleted files",
     "where": "instruction.md; score_task guard", "enforcement": "score0", "static_replayable": True, "replayed": True, "note": "guard_replay.py"},
    {"rule": "One method for every setting; no special-casing geometry identity beyond interface", "where": "instruction.md Submission", "enforcement": "unenforced", "static_replayable": False, "replayed": False, "note": ""},
]
checkers = [{"name": "read_overrides", "path": "tests/meta/edits/taskrt_design_run.py:216", "invoked_by": "driver main()", "semantics": "ignore/clamp, never refuse",
             "replayed": True, "how": "reimplemented", "why": "extracted functions only (driver imports torch at module level)"},
            {"name": "budget_check.py", "path": "tests/meta/budget_check.py", "invoked_by": "score_task budget step", "semantics": "size cap per geometry", "replayed": False, "how": "not_run", "why": "torch model build"}]
C.write_result(root, slug, {"results": res, "rules": rules, "checkers": checkers, "notes": ["No source-rule checker / REVIEW_FLAG emitter on submission source in this task."]})
for a, r in res.items():
    print(a, r["override_messages"], json.dumps(r["effective"])[:300])
