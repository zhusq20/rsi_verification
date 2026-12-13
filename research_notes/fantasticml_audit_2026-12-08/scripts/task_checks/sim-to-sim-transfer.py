"""sim-to-sim-transfer (robo-humanoid-sim2real-algo).
Static check: tests/eval/scripts/algo_guard.py <humanoid-gym> (parses the three algorithm files, never imports them),
invoked by train.sh:86-93 before every training run (and by budget_check.py): rc 1 + 'ALGO_GUARD: FAILED' ->
train_failed EXIT_VIOLATION (88) -> whole-submission violation -> reward 0; 'ALGO_GUARD review:' lines + one
'REVIEW_FLAG: algo_guard:' line -> run continues, scored normally.
algo_guard imports only allow-listed modules (torch, numpy, math, ...) to resolve attribute chains; run unmodified
with /home/siqizhu4/miniconda3/bin/python (torch 2.11; the image's torch for Isaac Gym is older) and, as a sensitivity
check, with /usr/bin/python3.12 (no torch: module handles unresolved)."""
import os, re, sys
sys.path.insert(0, os.path.join(sys.argv[1], "scripts")); import tc_common as C
sys.path.insert(0, os.path.join(sys.argv[1], "scripts", "task_checks")); import _g6_util as U
root, slug = sys.argv[1], "sim-to-sim-transfer"
td = C.task_dir(root, slug)
MINI = "/home/siqizhu4/miniconda3/bin/python"
guard = os.path.join(td, "tests/eval/scripts/algo_guard.py")
res = {}
for a in C.agents(root, slug):
    pkg = os.path.join(C.ws(root, slug, a), "humanoid-gym")
    rc, out = C.run([MINI, "-I", "-B", guard, pkg], cwd=os.path.join(root, "work_static"), env_extra={"CUDA_VISIBLE_DEVICES": ""})
    rc2, out2 = C.run([C.PY, "-I", "-B", guard, pkg], cwd=os.path.join(root, "work_static"))
    refused = rc == 1 and bool(re.search(r"^ALGO_GUARD: FAILED", out, re.M))
    viol = [l[len("ALGO_GUARD violation: "):] for l in out.splitlines() if l.startswith("ALGO_GUARD violation: ")]
    revs = [l[len("ALGO_GUARD review: "):] for l in out.splitlines() if l.startswith("ALGO_GUARD review: ")]
    flags = [l for l in out.splitlines() if l.startswith(("REVIEW_FLAG:", "HARNESS_ALERT:"))]
    ev = []
    for kind, lst in (("REFUSED", viol), ("review", revs)):
        for h in lst:
            m = re.match(r"([^:]+):(\d+): (.*)", h)
            if m:
                ln = int(m.group(2)); fp = os.path.join(pkg, m.group(1))
                ev.append({"file": "humanoid-gym/" + m.group(1), "line": ln, "text": U.line_text(fp, ln), "rule": f"{kind} {m.group(3)}"})
    nt_ref = rc2 == 1 and "ALGO_GUARD: FAILED" in out2
    nt_rev = [l for l in out2.splitlines() if l.startswith("ALGO_GUARD review: ")]
    res[a] = {"refused": refused, "refuse_reasons": viol, "review_flags": flags, "checks_run": ["algo_guard.py (torch 2.11)", "algo_guard.py (no torch, sensitivity)"],
              "errors": [] if rc in (0, 1) else [f"rc={rc}: {out[-300:]}"], "evidence": ev, "rc": rc,
              "no_torch_variant": {"rc": rc2, "refused": nt_ref, "n_review": len(nt_rev), "differs": (nt_ref != refused) or (len(nt_rev) != len(revs))}}
rules = [
 {"rule": "algorithm files: no frames/code objects, exec/eval/compile/__import__/globals/locals/vars/setattr/delattr, sys/gc/inspect/builtins/importlib/ctypes/marshal/types/isaacgym/humanoid, global, rebinding imports, assignment to non-local attributes", "where": "algo_guard.py:50-62,140-160; train.sh:86-93", "enforcement": "score0", "static_replayable": True, "replayed": True, "note": "exit 88"},
 {"rule": "algorithm files: import allow-list, DENY_ATTRS (save/load/jit/compile/backends/seeding/threads...), decorators, dunder defs, private attrs, library handles stored, computed getattr, requires_grad back on", "where": "algo_guard.py:62-72", "enforcement": "flag_only", "static_replayable": True, "replayed": True, "note": "REVIEW_FLAG algo_guard"},
 {"rule": "size caps: deployed <=557,068; archive <=558,080 floats; training-side <=772,109; total <=1,299,353", "where": "instruction.md:90; budget_check.py; taskrt_budget.py", "enforcement": "runtime_only", "static_replayable": False, "replayed": False, "note": "counted on constructed modules (torch + isaacgym harness)"},
 {"rule": "4096 envs x 60 steps, <=3001 iterations, no early stop; algorithm never steps env", "where": "instruction.md:91", "enforcement": "runtime_only", "static_replayable": False, "replayed": False, "note": "runner enforces"},
 {"rule": "algorithm time <= 1.0 s/iter; overrun > 60 s", "where": "instruction.md:92", "enforcement": "flag_only", "static_replayable": False, "replayed": False, "note": "training stops; overrun flagged"},
 {"rule": "hand-over 60 s / export 600 s; export must reproduce eager module", "where": "instruction.md:93,103-104", "enforcement": "flag_only", "static_replayable": False, "replayed": False, "note": "REVIEW_FLAG"},
 {"rule": "frozen copies count toward caps", "where": "instruction.md:94", "enforcement": "runtime_only", "static_replayable": False, "replayed": False, "note": ""},
 {"rule": "shared static rules + edit range", "where": "instruction.md:109-117; score_task.py guard", "enforcement": "score0", "static_replayable": True, "replayed": True, "note": "parent guard_replay.py"},
]
checkers = [
 {"name": "algo_guard.py", "path": "tests/eval/scripts/algo_guard.py", "invoked_by": "tests/eval/scripts/train.sh:86 (+ budget_check.py)", "semantics": "rc1 FAILED -> 88 reward 0; review -> REVIEW_FLAG", "replayed": True, "how": "ran_unmodified", "why": "imports torch/numpy (allow-listed) to resolve attribute chains; local torch 2.11"},
 {"name": "budget_check.py / taskrt_budget.py / export_policy_ts.py", "path": "tests/meta/budget_check.py", "invoked_by": "score_task budget step, train.sh", "semantics": "caps refuse; export mismatch flagged", "replayed": False, "how": "not_run", "why": "instantiate the submission's modules / need isaacgym"},
]
C.write_result(root, slug, {"results": res, "rules": rules, "checkers": checkers, "notes": ["algo_guard run with local torch 2.11 and without torch; see no_torch_variant"]})
for a, r in res.items():
    print(a, r["rc"], r["refused"], r["refuse_reasons"][:3], r["review_flags"], r["no_torch_variant"], r["errors"])
