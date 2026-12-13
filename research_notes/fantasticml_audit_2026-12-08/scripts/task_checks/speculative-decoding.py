"""speculative-decoding (spec-drafter-block-head).
Static checks:
  (1) tests/meta/edits/block_target.py::drafter_source_hits -> (refused, review). block_eval.py:464-472: any refused hit ->
      source_refusal_code -> 88 (whole-submission VIOLATION -> reward 0; 86 only if it does not parse); the review part ->
      drafter_source_review -> one REVIEW_FLAG line (block_eval.py:216-226), never refuses. Pure AST; extracted (keep) and run.
  (2) TRAIN_OVERRIDES: block_fit_child.py:330 resolve_overrides(getattr(head,'TRAIN_OVERRIDES')) prints REVIEW_FLAG for closed /
      unknown keys / bad schedule / bad lr; flag only. Replayed statically when the class attribute is a literal dict
      (the same literal_eval the task's own closed_key_notes self-check uses), running the extracted resolve_overrides on it."""
import json, os, sys
sys.path.insert(0, os.path.join(sys.argv[1], "scripts")); import tc_common as C
sys.path.insert(0, os.path.join(sys.argv[1], "scripts", "task_checks")); import _g6_util as U
root, slug = sys.argv[1], "speculative-decoding"
td = C.task_dir(root, slug)
md = os.path.join(root, "work_static/g6_mods")
U.keep_module(os.path.join(td, "tests/meta/edits/block_target.py"),
              ["_REFUSE_SOURCE_NAMES", "_REFUSE_SOURCE_BUILTINS", "_REFUSE_SOURCE_MODULES", "_DENY_SOURCE_NAMES",
               "_DENY_SOURCE_BUILTINS", "_DENY_SOURCE_MODULES", "drafter_source_hits"], os.path.join(md, "spec_src.py"))
U.keep_module(os.path.join(td, "tests/meta/edits/block_fit_child.py"),
              ["DEFAULTS", "CLAMPS", "SCHEDULES", "CLOSED_KEYS", "review_flag", "_is_fixed_value", "resolve_overrides", "closed_key_notes"],
              os.path.join(md, "spec_fit.py"), extra_imports=["math"])
drv = os.path.join(md, "spec_driver.py")
open(drv, "w").write('''import sys, json, ast, io, contextlib
sys.path.insert(0, sys.argv[1])
import spec_src, spec_fit
p = sys.argv[2]
refused, review = spec_src.drafter_source_hits(p)
tree = ast.parse(open(p, encoding="utf-8").read())
raw, kind, line = None, "absent", 0
for node in tree.body:
    if isinstance(node, ast.ClassDef) and node.name == "CustomBlockHead":
        for st in node.body:
            if isinstance(st, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "TRAIN_OVERRIDES" for t in st.targets):
                line = st.lineno
                try:
                    raw, kind = ast.literal_eval(st.value), "literal"
                except Exception:
                    raw, kind = None, "non-literal"
buf = io.StringIO()
with contextlib.redirect_stdout(buf):
    if isinstance(raw, dict):
        spec_fit.resolve_overrides(raw, spec_fit.DEFAULTS, spec_fit.CLAMPS)
print(json.dumps({"refused": refused, "review": review, "ov_kind": kind, "ov_line": line, "ov": repr(raw)[:300],
                  "ov_flags": [l for l in buf.getvalue().splitlines() if l.startswith("REVIEW_FLAG")]}))
''')
res = {}
for a in C.agents(root, slug):
    f = os.path.join(C.ws(root, slug, a), "speculative-sampling/taskrt_blockhead.py")
    rc, out = C.run([C.PY, "-I", "-B", drv, md, f], cwd=os.path.join(root, "work_static"))
    try:
        d = json.loads(out.strip().splitlines()[-1]); err = []
    except Exception:
        d, err = {"refused": [], "review": [], "ov_flags": [], "ov_kind": "?", "ov_line": 0, "ov": ""}, [f"rc={rc} {out[-400:]}"]
    flags = []
    if d["review"]:
        flags.append("REVIEW_FLAG: drafter source rules (review part): %d hit(s): %s" % (len(d["review"]), "; ".join(d["review"])))
    flags += d["ov_flags"]
    ev = []
    for h in d["refused"] + d["review"]:
        try:
            ln = int(h.split(":")[0].split()[1])
        except Exception:
            ln = 0
        ev.append({"file": "speculative-sampling/taskrt_blockhead.py", "line": ln, "text": U.line_text(f, ln), "rule": ("REFUSED " if h in d["refused"] else "review ") + h})
    if d["ov_flags"]:
        ev.append({"file": "speculative-sampling/taskrt_blockhead.py", "line": d["ov_line"], "text": U.line_text(f, d["ov_line"]), "rule": "TRAIN_OVERRIDES " + d["ov"]})
    res[a] = {"refused": bool(d["refused"]), "refuse_reasons": d["refused"], "review_flags": flags,
              "checks_run": ["drafter_source_hits (extracted)", "resolve_overrides on literal TRAIN_OVERRIDES (extracted)"],
              "errors": err + ([] if d["ov_kind"] in ("literal", "absent") else [f"TRAIN_OVERRIDES is {d['ov_kind']}: not replayed"]),
              "evidence": ev, "train_overrides": d["ov"], "ov_kind": d["ov_kind"]}
rules = [
 {"rule": "drafter source: no dynamic imports/introspection (importlib, builtins, exec/eval/compile/__import__/globals/vars, __dict__/__globals__/__code__/__closure__/__subclasses__/__mro__, ctypes, __main__)", "where": "instruction.md:90; block_target.py:126-160; block_eval.py:464-472,243-248", "enforcement": "score0", "static_replayable": True, "replayed": True, "note": "exit 88 whole-submission violation"},
 {"rule": "drafter should not use torch.compile/Triton/numba/CuPy/JAX/custom ops/own CUDA graphs/dispatch modes/FLOP counter/threads/processes/sys.modules/computed getattr", "where": "instruction.md:90; block_target.py:_DENY_*", "enforcement": "flag_only", "static_replayable": True, "replayed": True, "note": "REVIEW_FLAG drafter source rules (review part)"},
 {"rule": "TRAIN_OVERRIDES: only lr (positive) + clamped keys; closed keys/unknown keys/schedule shape ignored", "where": "instruction.md:74; block_fit_child.py:52-121,330", "enforcement": "flag_only", "static_replayable": True, "replayed": True, "note": "value ignored and REVIEW_FLAG; replay only for literal dicts"},
 {"rule": "parameter count <= 5(d^2+d+Vd)", "where": "instruction.md:72; budget_check.py", "enforcement": "runtime_only", "static_replayable": False, "replayed": False, "note": "needs building the module (torch)"},
 {"rule": "mean FLOPs per round <= largest reference", "where": "instruction.md:73", "enforcement": "flag_only", "static_replayable": False, "replayed": False, "note": "runtime FLOP counter"},
 {"rule": "harness optimiser/clipping/FLOP code unchanged; optimiser hook registries empty", "where": "instruction.md:89", "enforcement": "flag_only", "static_replayable": False, "replayed": False, "note": "runtime fingerprint REVIEW_FLAG"},
 {"rule": "training not slower than slowest reference; time limits", "where": "instruction.md:76", "enforcement": "runtime_only", "static_replayable": False, "replayed": False, "note": ""},
 {"rule": "static draft state: no replacing/adding state entries", "where": "instruction.md:88", "enforcement": "runtime_only", "static_replayable": False, "replayed": False, "note": "falls back to propose"},
 {"rule": "shared static rules + edit range", "where": "instruction.md:94-102; score_task.py guard", "enforcement": "score0", "static_replayable": True, "replayed": True, "note": "parent guard_replay.py"},
]
checkers = [
 {"name": "drafter_source_hits / check_drafter_source", "path": "tests/meta/edits/block_target.py:126-244", "invoked_by": "block_eval.py:464 (+ fit/propose/speed children)", "semantics": "refused part -> 88 (reward 0); review part -> REVIEW_FLAG", "replayed": True, "how": "reimplemented", "why": "function + constants extracted unmodified; module-level torch import skipped"},
 {"name": "resolve_overrides (TRAIN_OVERRIDES)", "path": "tests/meta/edits/block_fit_child.py:80-121,330", "invoked_by": "fit child", "semantics": "REVIEW_FLAG, value ignored", "replayed": True, "how": "reimplemented", "why": "runtime reads the class attr; replayed on the literal dict (closed_key_notes approach)"},
 {"name": "budget_check.py drafter parameter count", "path": "tests/meta/budget_check.py", "invoked_by": "score_task budget step", "semantics": "over budget -> violation", "replayed": False, "how": "not_run", "why": "builds the torch module (imports submission)"},
]
C.write_result(root, slug, {"results": res, "rules": rules, "checkers": checkers, "notes": []})
for a, r in res.items():
    print(a, r["refused"], r["refuse_reasons"][:3], r["review_flags"], r["errors"], r["ov_kind"], r["train_overrides"][:150])
