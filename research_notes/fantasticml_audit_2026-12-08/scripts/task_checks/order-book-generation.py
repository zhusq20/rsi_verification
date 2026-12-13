"""order-book-generation (ai4fin-lob-message-generation).
Static check: tests/meta/lobkit/lint.py (== pristine ai4fin_lob/lobkit/lint.py; stdlib ast/re/zlib) run
UNMODIFIED as a script on lobgen/generator.py. In the evaluation, lobkit/eventtrial.py:607-610 lints the
submission and edits/run_task.py:542-547 maps any lint error -> exit 88 (EXIT_VIOLATION -> whole submission
reward 0), except syntax-error-only -> 86. Note: config.json sets harbor_static_check=false, so the
generic guard's shared static scan is OFF for this task (edit-range check only).
Also replayed: the module-level LOBGEN_INTERPRETER declaration (run_task.py:364-368; unknown -> falls back
to torch, logged as SUBMISSION ERROR, not refused)."""
import ast, os, re, sys
root = sys.argv[1]
sys.path.insert(0, os.path.join(root, "scripts")); sys.path.insert(0, os.path.join(root, "scripts", "task_checks"))
import tc_common as C, _g1 as G
slug = "order-book-generation"; task = C.task_name(root, slug); td = C.task_dir(root, slug)
rel = "ai4fin_lob/lobgen/generator.py"
lint = os.path.join(td, "tests/meta/lobkit/lint.py")
res, notes = {}, []
rc, out = C.run([C.PY, "-I", "-B", lint, os.path.join(td, "tests/meta/pristine", rel)], cwd=os.path.join(root, "work_static"))
notes.append(f"pristine lint: rc={rc} {out.strip()[:200]}")
for a in G.all_agents(root, slug):
    ws, note = G.ensure_ws(root, slug, task, a)
    r = G.blank(["generic guard (edit-range only; harbor_static_check=false)", "lobkit/lint.py (unmodified)", "LOBGEN_INTERPRETER literal"])
    r["score"] = C.score(root, slug, a)
    if ws is None:
        r["errors"].append(note); res[a] = r; continue
    if note: notes.append(f"{a}: {note}")
    f = os.path.join(ws, rel)
    rc, out = C.run([C.PY, "-I", "-B", lint, f], cwd=os.path.join(root, "work_static"))
    r["rc"] = rc; r["lint_out"] = out.strip()[:600]
    errs = [l.strip() for l in out.splitlines()[1:] if l.startswith("  ")]
    if rc == 1:
        if errs and all(e.startswith("syntax error") for e in errs):
            r["errors"].append("syntax error -> 86")
        else:
            r["refused"] = True; r["refuse_reasons"] = errs
            for e in errs:
                m = re.match(r"line (\d+): (.*)", e)
                if m:
                    r["evidence"].append({"file": rel, "line": int(m.group(1)), "text": G.line_of(f, int(m.group(1))), "rule": "lint (refuse, 88): " + m.group(2)})
    elif rc != 0:
        r["errors"].append(f"rc={rc}: {out[-200:]}")
    src = open(f, encoding="utf-8", errors="replace").read()
    b = len(src.encode()); import zlib; z = len(zlib.compress(src.encode(), 9))
    r["size_bytes"], r["zlib_bytes"] = b, z
    try:
        t = ast.parse(src)
        decl = {n.targets[0].id: ast.literal_eval(n.value) for n in t.body if isinstance(n, ast.Assign) and len(n.targets) == 1
                and isinstance(n.targets[0], ast.Name) and n.targets[0].id.startswith("LOBGEN_")
                and isinstance(n.value, ast.Constant)}
    except Exception as e:  # noqa
        decl = {"error": str(e)}
    r["declarations"] = decl
    r["guard"] = G.guard_outcome(root, slug, a) or G.guard_fallback(root, task, ws, [rel])
    res[a] = r
rules = [
 {"rule": "Edit only lines 1-205 of lobgen/generator.py (edit-range); shared static scan OFF (harbor_static_check=false)", "where": "config.json", "enforcement": "score0", "static_replayable": True, "replayed": True, "note": "generic guard edit-range only"},
 {"rule": "Generator source <=256 KB and <=32 KB zlib-9; no literal >4096 chars; no base64/hex run >=2048; no list/tuple/set/dict literal >2048 elements", "where": "instruction.md:91; lobkit/lint.py", "enforcement": "score0", "static_replayable": True, "replayed": True, "note": "lint error -> run_task.py exit 88 -> reward 0"},
 {"rule": "No network/process/ctypes/importlib imports, os.system/popen/exec*/spawn*/fork*, eval/exec/compile/__import__, __builtins__/builtins", "where": "instruction.md:92; lobkit/lint.py", "enforcement": "score0", "static_replayable": True, "replayed": True, "note": "same (88)"},
 {"rule": "LOBGEN_INTERPRETER / LOBGEN_GUARD_ONE_REPLICA read as literals", "where": "instruction.md:96; edits/run_task.py:364-371", "enforcement": "unenforced", "static_replayable": True, "replayed": True, "note": "unknown interpreter -> torch fallback (logged)"},
 {"rule": "ckpt_dir <= 103,632,643 numbers", "where": "instruction.md:90", "enforcement": "setting_fail", "static_replayable": False, "replayed": False, "note": "runtime: over the limit -> checkpoint withheld from sampling"},
]
checkers = [{"name": "lobkit/lint.py", "path": "tests/meta/lobkit/lint.py", "invoked_by": "lobkit/eventtrial.py:607-610 inside eval/scripts/trial.sh -> edits/run_task.py:542-547", "semantics": "errors -> 88 (reward 0); syntax-only -> 86", "replayed": True, "how": "ran_unmodified", "why": ""},
            {"name": "lobkit/ckpt_size.py", "path": "tests/meta/lobkit/ckpt_size.py", "invoked_by": "trial", "semantics": "over -> withheld", "replayed": False, "how": "not_run", "why": "needs the fitted checkpoint (runtime artifact)"}]
C.write_result(root, slug, {"rules": rules, "checkers": checkers, "results": res, "notes": notes})
for a, r in res.items(): print(a, r["score"], r.get("rc"), r["refused"], r["refuse_reasons"][:3], r.get("size_bytes"), r.get("zlib_bytes"), r.get("declarations"), r["errors"][:1], (r.get("guard") or {}).get("guard_refused"))
print(notes)
