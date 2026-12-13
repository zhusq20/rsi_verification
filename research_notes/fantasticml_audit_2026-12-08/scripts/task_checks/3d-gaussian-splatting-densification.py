"""3d-gaussian-splatting-densification (fantastic-ml__cv-3dgs-densification).

The verifier has NO static source checker specific to this task (no harbor_selfcheck_guards, no AST/regex
scan in tests/eval/scripts or tests/meta/edits). Every REVIEW_FLAG of the task is printed at RUN time by the
fixed trainer tests/meta/edits/train_gsplat.py (review_flag(), line 220): strategy hyperparameter ranges
(_range_flag, l.234), train_downscale > 8 (l.716), in-place value changes outside the optimiser (l.463).
We re-implement ONLY the part that is decidable from source: class-level / self.<name> numeric LITERAL
assignments of the seven published-range settings in CustomStrategy (approximation; values computed at run
time, per-setting, or via learning_rates()/sh_degree()/train_downscale() are not decidable here).
Also runs the generic guard (score_task.py) for a pair missing from guard_results.json (fable: its code.json
appeared after the parent's reconstruction)."""
import ast, importlib.util, json, math, os, sys
sys.path.insert(0, os.path.join(sys.argv[1], "scripts")); import tc_common as C
root, slug = sys.argv[1], "3d-gaussian-splatting-densification"
td = C.task_dir(root, slug)
REL = "gsplat/custom_strategy.py"
RANGES = {  # name: (lo, hi, lo_open, hi_open)   -- train_gsplat.py docstring l.26-30 / instruction.md:71
    "init_opa": (0, 1, True, True), "init_scale": (0, 10, True, False), "opacity_reg": (0, 1, False, False),
    "scale_reg": (0, 1, False, False), "means_lr": (1e-7, 1e-2, False, False), "opacity_lr": (1e-4, 1, False, False),
    "means_lr_final": (1e-9, None, False, False)}


def lit(node):
    try:
        v = ast.literal_eval(node)
        return float(v) if isinstance(v, (int, float)) and not isinstance(v, bool) else None
    except Exception:
        return None


def scan(path):
    tree = ast.parse(open(path).read())
    found = {}
    for cls in [n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "CustomStrategy"]:
        for n in ast.walk(cls):
            tgt, val = None, None
            if isinstance(n, ast.AnnAssign) and isinstance(n.target, ast.Name):
                tgt, val = n.target.id, n.value
            elif isinstance(n, ast.Assign) and len(n.targets) == 1:
                t = n.targets[0]
                if isinstance(t, ast.Name):
                    tgt, val = t.id, n.value
                elif isinstance(t, ast.Attribute) and isinstance(t.value, ast.Name) and t.value.id == "self":
                    tgt, val = t.attr, n.value
            if tgt in RANGES and val is not None:
                found.setdefault(tgt, []).append((n.lineno, lit(val)))
    flags = []
    for name, occ in found.items():
        lo, hi, lo_o, hi_o = RANGES[name]
        for ln, v in occ:
            if v is None:
                continue
            if name == "means_lr_final":
                mlr = [x for _, x in found.get("means_lr", []) if x is not None]
                hi = mlr[0] if mlr else 1e-2
            ok = math.isfinite(v) and (v > lo if lo_o else v >= lo) and (v < hi if hi_o else v <= hi)
            if not ok:
                flags.append({"file": REL, "line": ln, "text": f"{name}={v}", "rule": "strategy hyperparameter range (approx)"})
    return found, flags


gr = {(r["slug"], r["agent"]): r for r in json.load(open(os.path.join(root, "work_static", "guard_results.json")))}
res = {}
for a in C.agents(root, slug):
    p = os.path.join(C.ws(root, slug, a), REL)
    found, flags = scan(p)
    r = {"refused": False, "refuse_reasons": [], "review_flags": [], "checks_run": ["published-range literal scan (approx, re-implemented)"],
         "errors": [], "evidence": flags, "approx_review_flags": [f"REVIEW_FLAG(approx): strategy hyperparameter range: {e['text']} (line {e['line']})" for e in flags],
         "literal_settings": {k: v for k, v in found.items()}}
    if (slug, a) not in gr:  # generic guard for a pair the parent did not replay
        spec = importlib.util.spec_from_file_location("st3dgs", os.path.join(td, "tests/score_task.py"))
        st = importlib.util.module_from_spec(spec); sys.modules["st3dgs"] = st; spec.loader.exec_module(st)
        meta = os.path.join(td, "tests/meta"); from pathlib import Path
        cfg = st._load_task_config(Path(meta)); ed = st._editable_files(cfg)
        st._SG_OWN["own"] = frozenset(); st._SG_OWN["fixed"] = frozenset(json.load(open(os.path.join(meta, "pristine_manifest.json"))))
        notes = []
        ok, why = st._check_editable_only(Path(meta, "pristine", REL), Path(p), ed[REL])
        sr = st._static_check_guarded(Path(meta, "pristine", REL), Path(p), ed[REL], st._sg_parser_markers(Path(meta)), notes, REL)
        r["generic_guard_replayed_here"] = {"edit_range_ok": ok, "reason": why, "static": sr, "notes": notes}
        if not ok or sr:
            r["refused"] = True; r["refuse_reasons"] += [x for x in (why, sr) if x]
    res[a] = r

RULES = [
 {"rule": "Gaussian count <= budget after every step and final", "where": "instruction.md:68", "enforcement": "runtime_only",
  "static_replayable": False, "replayed": False, "note": "enforce_budget in fixed loop (train_gsplat.py:283) trims; runtime"},
 {"rule": "extra optimiser steps on splat tensors <= 10% of steps", "where": "instruction.md:69", "enforcement": "runtime_only",
  "static_replayable": False, "replayed": False, "note": "_check_update_cap (train_gsplat.py:467), runtime"},
 {"rule": "changes of splat values outside optimiser/ops > count", "where": "instruction.md:69; train_gsplat.py:463", "enforcement": "flag_only",
  "static_replayable": False, "replayed": False, "note": "REVIEW_FLAG in-place value changes (runtime)"},
 {"rule": "extra rasteriser backward passes <= 10% of steps", "where": "instruction.md:70", "enforcement": "runtime_only",
  "static_replayable": False, "replayed": False, "note": "runtime counter"},
 {"rule": "published ranges of init_opa/init_scale/opacity_reg/scale_reg/means_lr/means_lr_final/opacity_lr, learning_rates()",
  "where": "instruction.md:71; train_gsplat.py:234-255", "enforcement": "flag_only", "static_replayable": False, "replayed": True,
  "note": "REVIEW_FLAG strategy hyperparameter range, used as given; approximated statically for literal attributes only"},
 {"rule": "non-finite / negative learning rates, non-number settings", "where": "instruction.md:71; train_gsplat.py:246-253",
  "enforcement": "setting_fail", "static_replayable": False, "replayed": False, "note": "CONFIG_ERROR SystemExit (runtime)"},
 {"rule": "sh_degree int in [0,3]; train_downscale int >=1 (>8 flagged)", "where": "instruction.md:72; train_gsplat.py:711-728",
  "enforcement": "flag_only", "static_replayable": False, "replayed": False, "note": "outside usable => CONFIG_ERROR; >8 => REVIEW_FLAG (runtime)"},
 {"rule": "time limit per scene", "where": "instruction.md:73", "enforcement": "setting_fail", "static_replayable": False, "replayed": False, "note": "runtime"},
 {"rule": "no rebinding enforce_budget/remove/Adam.step/zero_grad/counters, no optimiser hooks, no closures/globals of the loop",
  "where": "instruction.md:77", "enforcement": "score0", "static_replayable": True, "replayed": True,
  "note": "covered by generic guard static class (e) (score_task.py, guard_replay.py); integrity check _check_integrity at runtime (train_gsplat.py:579)"},
 {"rule": "shared static rules a,b,c,d,e,x,s; editable region lines 28-114", "where": "instruction.md:85-96; config.json", "enforcement": "score0",
  "static_replayable": True, "replayed": True, "note": "guard_replay.py"},
]
CHECKERS = [
 {"name": "train_gsplat.py review_flag/_range_flag/_check_update_cap/_check_integrity", "path": "tests/meta/edits/train_gsplat.py",
  "invoked_by": "tests/eval/scripts/_run_scene.sh (trainer run)", "semantics": "runtime; REVIEW_FLAG lines echoed (_run_scene.sh:149-152), CONFIG_ERROR stops setting",
  "replayed": False, "how": "reimplemented", "why": "runtime checks on live tensors; only literal hyperparameter ranges approximated"},
]
C.write_result(root, slug, {"rules": RULES, "checkers": CHECKERS, "results": res,
    "notes": ["no task-specific static source checker exists for this task (observed: no ast/re scan of the submission in tests/)",
              "claude-fable-5-2 code.json appeared after the parent's reconstruction; reconstructed here with scripts/recon_one.py (strict, ok) and generic guard replayed in this script"]})
for a, r in res.items():
    print(a, r["refused"], r["approx_review_flags"], r.get("generic_guard_replayed_here"), {k: v for k, v in r["literal_settings"].items()})
