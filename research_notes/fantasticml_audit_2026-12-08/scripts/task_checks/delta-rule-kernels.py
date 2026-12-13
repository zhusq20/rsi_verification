"""delta-rule-kernels (mlsys-delta-prefill-decomposition): run tests/eval/scripts/check_surface.py UNMODIFIED
(stdlib ast/pathlib/importlib.util; without --purge) on each reconstructed fla-prefill/ tree.
_eval.sh:117-129: exit 2 -> violation 88 (whole run invalid) unless every INVALID_REASON is 'does not parse'
(then submission failure); REVIEW_FLAG lines log-only."""
import os, re, sys
sys.path.insert(0, os.path.join(sys.argv[1], "scripts")); import tc_common as C
root, slug = sys.argv[1], "delta-rule-kernels"
td = C.task_dir(root, slug)
S = os.path.join(td, "tests/eval/scripts")
res = {}
ctl_rc, ctl_out = C.run([C.PY, "-I", "-B", os.path.join(S, "check_surface.py"), "--pkg", os.path.join(td, "tests/meta/pristine/fla-prefill"),
                         "--allowed", os.path.join(S, "pristine_files.txt")], cwd=os.path.join(root, "work_static"))
notes = [f"control (pristine tree): rc={ctl_rc} {ctl_out.strip()[:200]}"]
for a in C.agents(root, slug):
    pkg = os.path.join(C.ws(root, slug, a), "fla-prefill")
    rc, out = C.run([C.PY, "-I", "-B", os.path.join(S, "check_surface.py"), "--pkg", pkg, "--allowed", os.path.join(S, "pristine_files.txt")],
                    cwd=os.path.join(root, "work_static"))
    flags = [l for l in out.splitlines() if l.startswith(("REVIEW_FLAG:", "HARNESS_ALERT:"))]
    inval = [l for l in out.splitlines() if l.startswith("INVALID_REASON:")]
    parse_only = inval and all(": does not parse (" in l for l in inval)
    ev = []
    for l in inval + flags:
        for m in re.finditer(r"(prefill_kernels/[\w./-]+):(\d+)", l):
            f, n = m.group(1), int(m.group(2))
            p = os.path.join(pkg, f)
            txt = open(p).read().splitlines()[n - 1].strip()[:200] if os.path.exists(p) else ""
            ev.append({"file": "fla-prefill/" + f, "line": n, "text": txt, "rule": l[:160]})
    res[a] = {"refused": rc == 2 and not parse_only, "refuse_reasons": inval, "review_flags": flags,
              "checks_run": ["check_surface.py"], "errors": [] if rc in (0, 2) else [f"rc={rc}: {out[-300:]}"],
              "evidence": ev, "n_files": len(C.changed_files(root, slug, a)), "score": C.score(root, slug, a), "rc": rc}
rules = [
    {"rule": "Submission is source inside prefill_kernels/ only: no file created outside it, no symlinks, no compiled binaries / bytecode / package metadata",
     "where": "instruction.md:69; check_surface.py:1-10,108-128; _eval.sh:117-129", "enforcement": "refuse", "static_replayable": True, "replayed": True,
     "note": "exit 88 whole-run invalid. Only published (text) files reconstructed; binaries never published -> not checkable"},
    {"rule": "Non-source file extension inside prefill_kernels/", "where": "check_surface.py:8-10", "enforcement": "flag_only", "static_replayable": True, "replayed": True, "note": ""},
    {"rule": "Code may not import harness modules, start threads/processes, signal/exit handlers, finalizers, frames/gc/sys.modules, exec/eval/compile/__import__",
     "where": "instruction.md:69 ('does not touch the measurement'); check_surface.py:11-16,190-230", "enforcement": "refuse", "static_replayable": True, "replayed": True, "note": "88"},
    {"rule": "socket/pdb/trace/tracemalloc imports, sys.stdout/stderr, os.write/dup/dup2/pipe/fdopen, os.environ[...] writes",
     "where": "check_surface.py:17-19", "enforcement": "flag_only", "static_replayable": True, "replayed": True, "note": ""},
    {"rule": "Installed packages / FLA source / input data unmodified", "where": "instruction.md:68; check_env.py", "enforcement": "refuse",
     "static_replayable": False, "replayed": False, "note": "digest check of the image at run time (88)"},
    {"rule": "Accuracy limits (0.01% elements, abs err 0.1, NaN)", "where": "instruction.md:64", "enforcement": "setting_fail", "static_replayable": False, "replayed": False, "note": "score_run.py runtime"},
    {"rule": "CUDA-graph capturability, no output caching, fresh inputs", "where": "instruction.md:73-76", "enforcement": "runtime_only", "static_replayable": False, "replayed": False,
     "note": "score_run.py plausibility checks: event/host window and below-traffic-bound are REVIEW_FLAG only (score_run.py:28,145,256)"},
    {"rule": "Timing clock replaced / processes outlive run", "where": "_eval.sh:175-181", "enforcement": "refuse", "static_replayable": False, "replayed": False, "note": "runtime"},
    {"rule": "Shared static rules + edit range + no deletion", "where": "instruction.md:83-91; score_task guard", "enforcement": "score0", "static_replayable": True, "replayed": True,
     "note": "replayed by guard_replay.py (allow_create true: created .py files statically checked)"},
]
checkers = [{"name": "check_surface.py", "path": "tests/eval/scripts/check_surface.py", "invoked_by": "_eval.sh:119 (every setting, before the submission runs)",
             "semantics": "exit2 -> 88 violation (unless only parse errors -> 86); REVIEW_FLAG log-only", "replayed": True, "how": "ran_unmodified", "why": ""},
            {"name": "check_env.py", "path": "tests/eval/scripts/check_env.py", "invoked_by": "_eval.sh:55-64", "semantics": "digest of image/env", "replayed": False, "how": "not_run", "why": "needs the task image"},
            {"name": "score_run.py", "path": "tests/eval/scripts/score_run.py", "invoked_by": "_eval.sh:196", "semantics": "accuracy refuse; plausibility REVIEW_FLAG", "replayed": False, "how": "not_run", "why": "needs run outputs"}]
C.write_result(root, slug, {"results": res, "rules": rules, "checkers": checkers, "notes": notes})
print(notes)
for a, r in res.items():
    print(a, r["rc"], r["n_files"], r["refused"], r["refuse_reasons"][:3], r["review_flags"][:4], r["errors"])
