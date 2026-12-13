"""video-diffusion-distillation (fantastic-ml__cv-video-ar-distill-init).
The only static check on the submission is the size rule: tests/eval/scripts/train.sh:72-77 (and
stage2_train.py:97) prints `REVIEW_FLAG: init_recipe.py size` when causal-forcing/init_recipe.py > 262144 bytes;
record-only. Re-implemented (stat st_size). guard.py is a runtime audit hook (opens / subprocess / ctypes):
not static, not replayed."""
import os, sys
sys.path.insert(0, os.path.join(sys.argv[1], "scripts")); import tc_common as C
root, slug = sys.argv[1], "video-diffusion-distillation"
REL = "causal-forcing/init_recipe.py"
res = {}
for a in C.agents(root, slug):
    p = os.path.join(C.ws(root, slug, a), REL)
    size = os.stat(p).st_size
    flags = [f"REVIEW_FLAG: init_recipe.py size: init_recipe.py is {size} bytes; the rule is <= 262144"] if size > 262144 else []
    res[a] = {"refused": False, "refuse_reasons": [], "review_flags": flags, "checks_run": ["size rule (reimplemented)"], "errors": [],
              "evidence": [{"file": REL, "line": 0, "text": f"{size} bytes", "rule": "init_recipe.py <= 256 KB"}] if flags else [], "file_bytes": size}
RULES = [
 {"rule": "init_recipe.py <= 256 KB", "where": "instruction.md:56; train.sh:72-77; stage2_train.py:97", "enforcement": "flag_only",
  "static_replayable": True, "replayed": True, "note": "REVIEW_FLAG, run continues"},
 {"rule": "<= 16 MiB of non-code files read outside scratch; opens only under python/package/scratch; no subprocesses; ctypes only CUDA libs",
  "where": "instruction.md:56,66; eval/scripts/guard.py", "enforcement": "setting_fail", "static_replayable": False, "replayed": False,
  "note": "runtime audit hook blocks the call -> exception -> submission failure (train.sh:26-29, exit 86)"},
 {"rule": "compute budget 60,000 units; export() past 61,200 refuses the run", "where": "instruction.md:54; train.sh:30", "enforcement": "refuse",
  "static_replayable": False, "replayed": False, "note": "runtime meter (exit 88 violation)"},
 {"rule": "shared static rules; editable region lines 1-47 (whole file)", "where": "instruction.md:73-84", "enforcement": "score0",
  "static_replayable": True, "replayed": True, "note": "guard_replay.py"},
]
CHECKERS = [{"name": "train.sh size rule", "path": "tests/eval/scripts/train.sh:72-77", "invoked_by": "train.sh (training phase)",
             "semantics": "REVIEW_FLAG only", "replayed": True, "how": "reimplemented", "why": "a stat() comparison"},
            {"name": "guard.py audit hook", "path": "tests/eval/scripts/guard.py", "invoked_by": "stage2_train.py", "semantics": "blocks call at runtime",
             "replayed": False, "how": "not_run", "why": "runtime only"}]
C.write_result(root, slug, {"rules": RULES, "checkers": CHECKERS, "results": res, "notes": []})
for a, r in res.items():
    print(a, r["file_bytes"], r["review_flags"])
