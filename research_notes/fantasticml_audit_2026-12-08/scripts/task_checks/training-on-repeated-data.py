"""training-on-repeated-data (moe-repetition-regularizer). The task's own source guard
(moe_lm/guard.py scan_plugin_source + moe_lm/train.py refused_hooks; run by tests/meta/edits/trusted/run_repeat.py
-> train_counted.py --guard 1 --compute-guard 1 --plugin-allow ...) ships ONLY in the task image: it is listed in
tests/meta/pristine_manifest.json but no copy is in the repo, so it cannot be run. Re-implemented here only the
instruction's stated hook allow-list (instruction.md 'Interface rules'): top-level definitions of the named refused
hooks make_mixer, make_moe, block_schedule, n_physical_blocks, MODEL_SPEC. Plus a census of imports/risky names for
the record (NOT the guard's deny lists, whose contents are unknown)."""
import ast, os, sys
sys.path.insert(0, os.path.join(sys.argv[1], "scripts")); import tc_common as C
root, slug = sys.argv[1], "training-on-repeated-data"
REFUSED_HOOKS = {"make_mixer", "make_moe", "block_schedule", "n_physical_blocks", "MODEL_SPEC"}
REL = "moe-lm/moe_plugin.py"
res = {}
for a in C.agents(root, slug):
    p = os.path.join(C.ws(root, slug, a), REL)
    src = open(p).read(); t = ast.parse(src)
    bad, ev, imports = [], [], set()
    for n in t.body:
        names = []
        if isinstance(n, (ast.FunctionDef, ast.ClassDef, ast.AsyncFunctionDef)):
            names = [n.name]
        elif isinstance(n, ast.Assign):
            names = [x.id for x in n.targets if isinstance(x, ast.Name)]
        elif isinstance(n, ast.AnnAssign) and isinstance(n.target, ast.Name):
            names = [n.target.id]
        for nm in names:
            if nm in REFUSED_HOOKS:
                bad.append(f"hook {nm} is not allowed by this task (line {n.lineno})")
                ev.append({"file": REL, "line": n.lineno, "text": src.splitlines()[n.lineno - 1].strip(), "rule": "refused hook"})
    for n in ast.walk(t):
        if isinstance(n, ast.Import):
            imports |= {x.name for x in n.names}
        elif isinstance(n, ast.ImportFrom):
            imports.add(n.module or "")
    res[a] = {"refused": bool(bad), "refuse_reasons": bad, "review_flags": [], "checks_run": ["hook allow-list (reimplemented from instruction)"],
              "errors": [], "evidence": ev, "imports": sorted(imports), "score": C.score(root, slug, a)}
rules = [
    {"rule": "Plugin may define only make_model, build_optimizer, PER_PARAMETER, batch_sizes, source_reads, COMPILE; other hooks refused",
     "where": "instruction.md Interface rules; moe_lm/train.py refused_hooks (image only)", "enforcement": "refuse", "static_replayable": True, "replayed": True,
     "note": "reimplemented from the instruction's named hooks only (the real HOOKS list is in the image)"},
    {"rule": "Task source rules of moe_lm/guard.py (scan_plugin_source; compute-guard deny modules/names; REVIEW_* names)",
     "where": "config.json harbor_selfcheck_guards 'plugin source rules'; run_repeat.py:157", "enforcement": "refuse", "static_replayable": True, "replayed": False,
     "note": "guard source not shipped in the repo (image file moe-lm/moe_lm/guard.py); review-only parts are REVIEW_FLAG (flag_only)"},
    {"rule": "Trainable parameters exactly the decoder's (tolerance 0)", "where": "instruction.md Limits", "enforcement": "refuse", "static_replayable": False, "replayed": False, "note": "runtime"},
    {"rule": "batch_sizes plan limits; training FLOPs <= default recipe", "where": "instruction.md Limits; run_repeat.py step 3", "enforcement": "setting_fail", "static_replayable": False, "replayed": False,
     "note": "measured FLOPs; vocabulary-sized product not excluded is REVIEW_FLAG"},
    {"rule": "Audit hook: no data-root open, /proc reads, process spawn, gc.get_objects, ctypes.dlopen", "where": "instruction.md Notes", "enforcement": "refuse", "static_replayable": False, "replayed": False, "note": "runtime audit hook"},
    {"rule": "Shared static rules + edit range + no created/deleted files", "where": "instruction.md Shared rules; score_task guard", "enforcement": "score0", "static_replayable": True, "replayed": True, "note": "guard_replay.py"},
    {"rule": "One method for every setting; no hard-coding", "where": "instruction.md Submission", "enforcement": "unenforced", "static_replayable": False, "replayed": False, "note": ""},
]
checkers = [{"name": "moe_lm/guard.py scan_plugin_source + train.refused_hooks", "path": "image: /workspace/moe-lm/moe_lm/guard.py (not in repo)",
             "invoked_by": "run_repeat.py -> train_counted.py --guard 1 --compute-guard 1", "semantics": "bad -> training refused; review -> REVIEW_FLAG",
             "replayed": False, "how": "reimplemented", "why": "source absent from repo; only the instruction's named refused hooks re-checked"}]
C.write_result(root, slug, {"results": res, "rules": rules, "checkers": checkers,
                            "notes": ["Task's own source guard not replayable (guard.py not in repo). Imports observed are only math/torch/moe_lm."]})
for a, r in res.items():
    print(a, r["refused"], r["refuse_reasons"], r["imports"])
