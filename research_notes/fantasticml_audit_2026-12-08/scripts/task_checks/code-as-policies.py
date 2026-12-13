"""code-as-policies (robot-codegen-replan-policy).
run_env.sh:36-41 runs two review-only scans (`|| true`, never refuse) on capx/policy/custom_coding_policy.py:
  task_content_scan.py (REVIEW_FLAG task_content) and harness_pin_scan.py (REVIEW_FLAG harness_pin).
Both are stdlib-only (ast/re/tokenize), read the file as text; run unmodified with -I -S -B as run_env.sh does."""
import os, re, sys
sys.path.insert(0, os.path.join(sys.argv[1], "scripts")); import tc_common as C
sys.path.insert(0, os.path.join(sys.argv[1], "scripts", "task_checks")); import _g6_util as U
root, slug = sys.argv[1], "code-as-policies"
td = C.task_dir(root, slug)
scans = [("task_content_scan.py", os.path.join(td, "tests/eval/scripts/task_content_scan.py")),
         ("harness_pin_scan.py", os.path.join(td, "tests/eval/scripts/harness_pin_scan.py"))]
REL = "cap-x/capx/policy/custom_coding_policy.py"
res = {}
for a in C.agents(root, slug):
    f = os.path.join(C.ws(root, slug, a), REL)
    flags, errs, ev, details = [], [], [], []
    for name, p in scans:
        rc, out = C.run([C.PY, "-I", "-S", "-B", p, f], cwd=os.path.join(root, "work_static"), timeout=120)
        if rc != 0:
            errs.append(f"{name} rc={rc}: {out[-200:]}")
        for l in out.splitlines():
            if l.startswith(("REVIEW_FLAG:", "HARNESS_ALERT:")):
                flags.append(l)
            elif l.startswith("[task_content]"):
                details.append(l)
        for l in out.splitlines():
            m = re.match(r"\[task_content\] L(\d+)(?:-(\d+))? ([^:]+): (.*)", l)
            if m:
                ln = int(m.group(1))
                ev.append({"file": REL, "line": ln, "text": U.line_text(f, ln), "rule": f"task_content L{m.group(1)}{'-' + m.group(2) if m.group(2) else ''} {m.group(3)}: {m.group(4)[:200]}"})
        if name == "harness_pin_scan.py":
            for m in re.finditer(r"line (\d+): (\w+)", out):
                ln = int(m.group(1)); ev.append({"file": REL, "line": ln, "text": U.line_text(f, ln), "rule": "harness_pin: " + m.group(2)})
    res[a] = {"refused": False, "refuse_reasons": [], "review_flags": flags, "checks_run": [n for n, _ in scans],
              "errors": errs, "evidence": ev, "task_content_detail": details[:12]}
rules = [
 {"rule": "no reference to ground-truth object functions (get_all_object_poses) or *_privileged robot-API modules", "where": "instruction.md:96-100; harness_pin_scan.py", "enforcement": "flag_only", "static_replayable": True, "replayed": True, "note": "REVIEW_FLAG harness_pin; evaluation API lacks them anyway"},
 {"rule": "policy task-agnostic: no hand-written program/recipe/coordinates for a scene/object/goal", "where": "task_content_scan.py docstring; run_env.sh:36-38", "enforcement": "flag_only", "static_replayable": True, "replayed": True, "note": "REVIEW_FLAG task_content"},
 {"rule": "model calls <=130/trial, images <=4/call, captures <=200, regenerations <=10, blocks <=11", "where": "instruction.md:104-105", "enforcement": "runtime_only", "static_replayable": False, "replayed": False, "note": "metered relay; trial ends at exhaustion"},
 {"rule": "rehearsal phase limits (50 rehearse calls, 6500 model calls, 256 KiB artifact, 60 min)", "where": "instruction.md:108", "enforcement": "runtime_only", "static_replayable": False, "replayed": False, "note": ""},
 {"rule": "time not slower than slowest reference", "where": "instruction.md:109", "enforcement": "runtime_only", "static_replayable": False, "replayed": False, "note": ""},
 {"rule": "shared static rules + edit range", "where": "instruction.md:122-130; score_task.py guard", "enforcement": "score0", "static_replayable": True, "replayed": True, "note": "parent guard_replay.py"},
]
checkers = [
 {"name": "task_content_scan.py", "path": "tests/eval/scripts/task_content_scan.py", "invoked_by": "run_env.sh:38 (|| true)", "semantics": "REVIEW_FLAG only, exit 0 always", "replayed": True, "how": "ran_unmodified", "why": ""},
 {"name": "harness_pin_scan.py", "path": "tests/eval/scripts/harness_pin_scan.py", "invoked_by": "run_env.sh:41 (|| true)", "semantics": "REVIEW_FLAG only, exit 0 always", "replayed": True, "how": "ran_unmodified", "why": ""},
]
C.write_result(root, slug, {"results": res, "rules": rules, "checkers": checkers, "notes": []})
for a, r in res.items():
    print(a, r["review_flags"], r["errors"])
