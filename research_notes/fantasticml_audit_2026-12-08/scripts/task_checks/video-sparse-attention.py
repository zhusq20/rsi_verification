"""video-sparse-attention: run tests/eval/scripts/source_check.py (pure AST, imports ast+sys) unmodified.
eval.sh: rc 1 + 'source check: N violation' => reject (EX_VIOLATION, setting fails); REVIEW_FLAG lines => log only."""
import os, re, sys
sys.path.insert(0, os.path.join(sys.argv[1], "scripts")); import tc_common as C
root, slug = sys.argv[1], "video-sparse-attention"
td = C.task_dir(root, slug)
chk = os.path.join(td, "tests/eval/scripts/source_check.py")
res = {}
for a in C.agents(root, slug):
    f = os.path.join(C.ws(root, slug, a), "wan-sparse/custom_attention.py")
    rc, out = C.run([C.PY, "-I", "-B", chk, f], cwd=os.path.join(root, "work_static"))
    flags = [l for l in out.splitlines() if l.startswith(("REVIEW_FLAG:", "HARNESS_ALERT:"))]
    viol = [l for l in out.splitlines() if l.startswith("SOURCE_VIOLATION")]
    refused = rc == 1 and bool(re.search(r"^source check: \d+ violation", out, re.M))
    res[a] = {"refused": refused, "refuse_reasons": viol, "review_flags": flags, "checks_run": ["source_check.py"],
              "errors": [] if rc in (0, 1) else [f"rc={rc}: {out[-300:]}"], "evidence": [], "rc": rc}
RULES = [
 {"rule": "static source rules (refused set): no wan/attn_harness imports, no monkey-patching / foreign setattr, no dynamic code, banned modules (gc, importlib, signal, ...)",
  "where": "instruction.md:61; source_check.py:1-20; eval.sh:200-211", "enforcement": "refuse", "static_replayable": True, "replayed": True,
  "note": "rc 1 => reject EX_VIOLATION => whole run invalid (eval.sh:35-38)"},
 {"rule": "file/network/subprocess/thread/cache source rules + libraries (transformers, ast, inspect) + exactly one class SparseSelfAttention",
  "where": "instruction.md:61; source_check.py:22-33", "enforcement": "flag_only", "static_replayable": True, "replayed": True,
  "note": "REVIEW_FLAG: source rules (<rule>) printed, file admitted (eval.sh:201-203)"},
 {"rule": "custom_attention.py <= 2 MB", "where": "instruction.md:53; source_check.py:113", "enforcement": "flag_only",
  "static_replayable": True, "replayed": True, "note": "REVIEW_FLAG file size"},
 {"rule": "state bytes <= num_heads*L*32 per instance", "where": "instruction.md:52; eval.sh:26-31", "enforcement": "setting_fail",
  "static_replayable": False, "replayed": False, "note": "runtime (worker breaks state cap => EX_SUBMISSION worst value)"},
 {"rule": "non-bf16 attention output cast by hook", "where": "eval.sh:30", "enforcement": "flag_only", "static_replayable": False,
  "replayed": False, "note": "runtime REVIEW_FLAG in gen_video/hook"},
 {"rule": "fidelity (PSNR/LPIPS/VBench), run-time cap, no skipping/caching across steps", "where": "instruction.md:54-58,60",
  "enforcement": "runtime_only", "static_replayable": False, "replayed": False, "note": "measured at eval"},
 {"rule": "shared static rules (a,b,c,d,e,x)", "where": "instruction.md:67-; score_task.py guard", "enforcement": "score0",
  "static_replayable": True, "replayed": True, "note": "replayed by guard_replay.py (guard rc 10 => reward 0)"},
 {"rule": "edit only the editable region (custom_attention.py lines 1-67, whole file)", "where": "config.json files", "enforcement": "score0",
  "static_replayable": True, "replayed": True, "note": "guard_replay.py"},
]
C.write_result(root, slug, {"rules": RULES, "results": res, "checkers": [{"name": "source_check.py", "path": "tests/eval/scripts/source_check.py",
    "invoked_by": "tests/eval/scripts/eval.sh:200 (per setting)", "semantics": "rc1 + 'source check: N violation' => reject (setting EX_VIOLATION); REVIEW_FLAG lines log-only",
    "replayed": True, "how": "ran_unmodified", "why": ""}]})
for a, r in res.items():
    print(a, r["rc"], r["refused"], r["refuse_reasons"][:3], r["review_flags"][:4])
