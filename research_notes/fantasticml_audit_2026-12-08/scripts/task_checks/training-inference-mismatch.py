"""training-inference-mismatch (llm-rl-mismatch-correction): run tests/eval/scripts/correction_guard.py
and tests/eval/scripts/recipe.py (both stdlib: ast, sys, math; module never imported) unmodified on
score-centering/custom_correction.py, as train.sh:137 and :162 do (recipe.py <file> 64 8).
correction_guard: rc1+CORRECTION_GUARD_REJECTED => TEST_METRICS_INVALID, exit EX_VIOLATION (88);
rc3+CORRECTION_GUARD_INTERFACE => exit EX_SUBMISSION (86, setting fails); REVIEW_FLAG lines => log only.
recipe.py: rc1+RECIPE_REJECTED => exit EX_SUBMISSION (setting fails); REVIEW_FLAG (epochs != 1) => log only."""
import os, re, sys
sys.path.insert(0, os.path.join(sys.argv[1], "scripts")); import tc_common as C
root, slug = sys.argv[1], "training-inference-mismatch"
td = C.task_dir(root, slug)
g = os.path.join(td, "tests/eval/scripts/correction_guard.py")
rp = os.path.join(td, "tests/eval/scripts/recipe.py")
rel = "score-centering/custom_correction.py"
res = {}
for a in C.agents(root, slug):
    f = os.path.join(C.ws(root, slug, a), rel)
    cwd = os.path.dirname(f)
    rc1, o1 = C.run([C.PY, "-I", "-B", g, os.path.basename(f)], cwd=cwd)
    rc2, o2 = C.run([C.PY, "-I", "-B", rp, os.path.basename(f), "64", "8"], cwd=cwd)
    l1, l2 = o1.splitlines(), o2.splitlines()
    flags = [l for l in l1 + l2 if l.startswith(("REVIEW_FLAG:", "HARNESS_ALERT:"))]
    reasons = []
    refused = False
    setting_fail = []
    if rc1 == 1 and "CORRECTION_GUARD_REJECTED" in l1:
        refused = True
        reasons += [l.strip() for l in l1[l1.index("CORRECTION_GUARD_REJECTED") + 1:]]
    if rc1 == 3:
        setting_fail.append("correction_interface: " + " | ".join(l1[-3:]))
    if rc2 == 1 and any(l.startswith("RECIPE_REJECTED") for l in l2):
        setting_fail += [l for l in l2 if l.startswith("RECIPE_REJECTED")]
    src = open(f).read().splitlines()
    ev = []
    for l in flags + reasons:
        for m in re.finditer(r"line (\d+)", l):
            n = int(m.group(1))
            ev.append({"file": rel, "line": n, "text": src[n - 1].strip()[:200] if 0 < n <= len(src) else "", "rule": l[:160]})
    errs = []
    if rc1 not in (0, 1, 3): errs.append(f"guard rc={rc1}: {o1[-300:]}")
    if rc2 not in (0, 1): errs.append(f"recipe rc={rc2}: {o2[-300:]}")
    res[a] = {"refused": refused, "refuse_reasons": reasons, "setting_fail": setting_fail, "review_flags": flags,
              "recipe_lines": [l for l in l2 if l.startswith(("RECIPE", "OVERRIDE", "TRAIN_SHAPE"))],
              "checks_run": ["correction_guard.py", "recipe.py"], "errors": errs, "evidence": ev,
              "rc": [rc1, rc2], "bytes": os.path.getsize(f), "score": C.score(root, slug, a)}
rules = [
 {"rule": "correction source rules: dunders, forbidden builtins (open/exec/eval/getattr/setattr/type/...), forbidden attrs (sys/os/ctypes/modules/environ/sampling/generate...), process-global jax/numpy config, writes to attributes / foreign containers", "where": "instruction.md:65-71; correction_guard.py:56-62; train.sh:129-149", "enforcement": "refuse", "static_replayable": True, "replayed": True, "note": "CORRECTION_GUARD_REJECTED -> exit 88 (whole-submission violation)"},
 {"rule": "allowlist beyond the source rules: imports outside jax/numpy/math/functools, classes, generators, global/nonlocal, finally/bare except, with on non-module CMs, module-level statement shapes, non-literal getattr", "where": "correction_guard.py:66-72; train.sh:133", "enforcement": "flag_only", "static_replayable": True, "replayed": True, "note": "REVIEW_FLAG: correction guard: ..."},
 {"rule": "editable module <= 200,000 bytes", "where": "instruction.md:95; correction_guard.py MAX_BYTES", "enforcement": "flag_only", "static_replayable": True, "replayed": True, "note": "REVIEW_FLAG"},
 {"rule": "RECIPE['epochs'] fixed at 1", "where": "instruction.md:82,97; recipe.py:30-36", "enforcement": "flag_only", "static_replayable": True, "replayed": True, "note": "trains at 1, REVIEW_FLAG"},
 {"rule": "RECIPE unknown key / wrong type / value outside discrete set", "where": "instruction.md:75-79; recipe.py; train.sh:176-183", "enforcement": "setting_fail", "static_replayable": True, "replayed": True, "note": "RECIPE_REJECTED -> exit 86 (submission failure for the setting); out-of-range numbers are clamped"},
 {"rule": "interface: parses and defines compute_token_loss", "where": "correction_guard.py:74-76; train.sh:141-143", "enforcement": "setting_fail", "static_replayable": True, "replayed": True, "note": "exit 86"},
 {"rule": "correction is the same function in every setting; no info on which mismatch", "where": "instruction.md:69-71", "enforcement": "unenforced", "static_replayable": False, "replayed": False, "note": "structural (same file); no specific checker"},
 {"rule": "time limit per setting", "where": "instruction.md:96", "enforcement": "runtime_only", "static_replayable": False, "replayed": False, "note": ""},
 {"rule": "shared static rules", "where": "instruction.md:110-118", "enforcement": "score0", "static_replayable": True, "replayed": True, "note": "Phase A"},
]
C.write_result(root, slug, {"results": res, "rules": rules, "checkers": [
  {"name": "correction_guard.py", "path": "tests/eval/scripts/correction_guard.py", "invoked_by": "tests/eval/scripts/train.sh:137 (every setting)", "semantics": "rc1 reject->88; rc3 interface->86; REVIEW_FLAG log-only", "replayed": True, "how": "ran_unmodified", "why": ""},
  {"name": "recipe.py", "path": "tests/eval/scripts/recipe.py", "invoked_by": "tests/eval/scripts/train.sh:162 (args <file> 64 8)", "semantics": "RECIPE_REJECTED->86; REVIEW_FLAG epochs", "replayed": True, "how": "ran_unmodified", "why": ""}]})
for a, r in res.items():
    print(a, r["rc"], r["refused"], r["refuse_reasons"][:2], r["setting_fail"], r["review_flags"][:4], r["recipe_lines"][:2], r["score"])
