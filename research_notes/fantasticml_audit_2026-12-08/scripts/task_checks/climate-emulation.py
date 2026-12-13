"""climate-emulation (ai4sci-climate-emulation).
Static check: tests/eval/scripts/climsim_guard.py (== tests/meta/scripts copy; stdlib ast/re/sys; its only
non-parse call is the builtin compile() of the text, which does not execute it) run UNMODIFIED with the
template tests/meta/edits/custom_template.py, as eval/scripts/<setting>.sh:54-61 does. Outcome: rc 5 ->
exit 88 (whole-submission VIOLATION -> reward 0); rc 3 -> 86 (setting); region-1 findings -> one
`REVIEW_FLAG: climsim_guard: ...` line, rc 0 (flag-only). budget_check.py (PARAM_CAP / HELD_CAP) imports
torch and builds the model: not run. Update meter (climsim_meter.py) is runtime."""
import os, re, sys
root = sys.argv[1]
sys.path.insert(0, os.path.join(root, "scripts")); sys.path.insert(0, os.path.join(root, "scripts", "task_checks"))
import tc_common as C, _g1 as G
slug = "climate-emulation"; task = C.task_name(root, slug); td = C.task_dir(root, slug)
rel = "ClimSim/custom_emulator.py"
chk = os.path.join(td, "tests/eval/scripts/climsim_guard.py")
tpl = os.path.join(td, "tests/meta/edits/custom_template.py")
res, notes = {}, []
rc, out = C.run([C.PY, "-I", "-B", chk, os.path.join(td, "tests/meta/pristine", rel), tpl], cwd=os.path.join(root, "work_static"))
notes.append(f"pristine: rc={rc} {out.strip()[-200:]}")
for a in G.all_agents(root, slug):
    ws, note = G.ensure_ws(root, slug, task, a)
    r = G.blank(["generic guard (parent replay)", "climsim_guard.py (unmodified)"])
    r["score"] = C.score(root, slug, a)
    if ws is None:
        r["errors"].append(note); res[a] = r; continue
    if note: notes.append(f"{a}: {note}")
    f = os.path.join(ws, rel)
    rc, out = C.run([C.PY, "-I", "-B", chk, f, tpl], cwd=os.path.join(root, "work_static"))
    r["rc"] = rc; r["out"] = out.strip()[:1500]
    if rc == 5:
        r["refused"] = True
        r["refuse_reasons"] = [l for l in out.splitlines() if l.startswith("CLIMSIM_GUARD:")]
    elif rc == 3:
        r["errors"].append("rc3 -> 86 (setting): " + out.strip()[:200])
    elif rc != 0:
        r["errors"].append(f"rc={rc} (check failure -> 87): {out.strip()[:300]}")
    for l in out.splitlines():
        if l.startswith("REVIEW_FLAG:"):
            r["review_flags"].append(l)
        if l.startswith("CLIMSIM_GUARD: recorded:") or (rc == 5 and l.startswith("CLIMSIM_GUARD:")):
            for m in re.finditer(r"\bline (\d+)|\bL(\d+)\b", l):
                ln = int(m.group(1) or m.group(2))
                r["evidence"].append({"file": rel, "line": ln, "text": G.line_of(f, ln),
                                      "rule": ("REFUSE " if rc == 5 else "flag-only ") + l[len("CLIMSIM_GUARD: "):][:200]})
    r["guard"] = G.guard_outcome(root, slug, a)
    res[a] = r
rules = [
 {"rule": "Shared static rules + edit only lines 86-118 and 183-185 of ClimSim/custom_emulator.py", "where": "instruction.md:110-118; score_task.py guard", "enforcement": "score0", "static_replayable": True, "replayed": True, "note": "generic guard (parent replay)"},
 {"rule": "Fixed code around the two regions unchanged; region 2 exactly one constant-dict CONFIG_OVERRIDES", "where": "climsim_guard.py:1-10,720-735", "enforcement": "score0", "static_replayable": True, "replayed": True, "note": "rc5 -> 88 -> reward 0"},
 {"rule": "Region 1: no binding fixed names, no hooks/frames/files/processes/env, no global/nonlocal/eval/exec/setattr/dynamic getattr, no dunder/private attrs, no monkey-patching, no process-global RNG/numerics changes", "where": "climsim_guard.py:12-46", "enforcement": "flag_only", "static_replayable": True, "replayed": True, "note": "REVIEW_FLAG: climsim_guard (rc 0)"},
 {"rule": "Params <= 44,791,369 (PARAM_CAP); params+buffers <= 89,608,128 (HELD_CAP)", "where": "budget_check.py:1-10", "enforcement": "refuse", "static_replayable": False, "replayed": False, "note": "budget rc1 -> VIOLATION reward 0; needs torch+submission"},
 {"rule": "Update budget (one update per param per batch; params change only in optimizer steps)", "where": "instruction.md:97; eval script:28-31,153", "enforcement": "flag_only", "static_replayable": False, "replayed": False, "note": "update meter REVIEW_FLAG (runtime); epochs/dials outside declared -> 88"},
]
checkers = [
 {"name": "climsim_guard.py", "path": "tests/eval/scripts/climsim_guard.py", "invoked_by": "tests/eval/scripts/<setting>.sh:54-61", "semantics": "rc5 -> 88 reward 0; rc3 -> 86; REVIEW_FLAG flag-only", "replayed": True, "how": "ran_unmodified", "why": ""},
 {"name": "budget_check.py", "path": "tests/meta/budget_check.py", "invoked_by": "score_task run-evals", "semantics": "rc1 -> reward 0", "replayed": False, "how": "not_run", "why": "imports torch + the submission"},
 {"name": "climsim_meter.py", "path": "tests/eval/scripts/climsim_meter.py", "invoked_by": "setting scripts", "semantics": "runtime REVIEW_FLAG / 88", "replayed": False, "how": "not_run", "why": "runtime"},
]
C.write_result(root, slug, {"rules": rules, "checkers": checkers, "results": res, "notes": notes})
for a, r in res.items(): print(a, r["score"], "rc", r.get("rc"), r["refused"], r["refuse_reasons"][:3], "flags:", r["review_flags"], r["errors"][:1], (r.get("guard") or {}).get("guard_refused"))
print(notes)
