"""single-cell-batch-integration (ai4bio-cell-representation-objective).
Static check: tests/meta/budget_check.py::static_refusals(source) -- pure AST, imported as a module
(module scope: stdlib imports + constants only; main() is NOT called: it imports torch/transformers and
the submission). Its hits are REVIEW_FLAG only ("REVIEW_FLAG: static: ..."); a parse failure -> 86.
The build-count (cap) part needs torch + the encoder config + importing the submission: not run."""
import importlib.util, os, re, sys
root = sys.argv[1]
sys.path.insert(0, os.path.join(root, "scripts")); sys.path.insert(0, os.path.join(root, "scripts", "task_checks"))
import tc_common as C, _g1 as G
slug = "single-cell-batch-integration"; task = C.task_name(root, slug); td = C.task_dir(root, slug)
rel = "Geneformer/taskrt_cell_representation.py"
spec = importlib.util.spec_from_file_location("cell_budget_static", os.path.join(td, "tests/meta/budget_check.py"))
bc = importlib.util.module_from_spec(spec); spec.loader.exec_module(bc)
pri = os.path.join(td, "tests/meta/pristine", rel)
pri_hits = bc.static_refusals(open(pri, encoding="utf-8", errors="replace").read())
res, notes = {}, [f"pristine static_refusals hits: {pri_hits}"]
for a in G.all_agents(root, slug):
    ws, note = G.ensure_ws(root, slug, task, a)
    r = G.blank(["generic guard (parent replay)", "budget_check.static_refusals"])
    if ws is None:
        r["errors"].append(note); res[a] = r; continue
    if note: notes.append(f"{a}: {note}")
    f = os.path.join(ws, rel)
    hits = bc.static_refusals(open(f, encoding="utf-8", errors="replace").read())
    r["guard"] = G.guard_outcome(root, slug, a)
    if hits and hits[0].startswith("does not parse"):
        r["errors"].append("does not parse -> 86 (setting worst value)")
    elif hits:
        r["review_flags"].append(("REVIEW_FLAG: static: " + "; ".join(hits[:6]))[:300])
        for h in hits:
            m = re.match(r"line (\d+): (.*)", h)
            if m:
                r["evidence"].append({"file": rel, "line": int(m.group(1)), "text": G.line_of(f, int(m.group(1))),
                                      "rule": "budget_check static (flag-only): " + m.group(2)})
    r["score"] = C.score(root, slug, a)
    res[a] = r
rules = [
 {"rule": "Shared static rules (score-line strings, print/stdout rebinding, hard exits, exec/eval/compile, frames/gc/ctypes, writes into imported modules / fixed names, function/autograd internals, file <=32 MiB)", "where": "instruction.md:89-97; score_task.py guard", "enforcement": "score0", "static_replayable": True, "replayed": True, "note": "generic guard (parent replay); rc10 -> reward 0"},
 {"rule": "Edit only lines 71-110 of taskrt_cell_representation.py; no created/deleted files", "where": "instruction.md (editable range), config.json", "enforcement": "score0", "static_replayable": True, "replayed": True, "note": "generic guard"},
 {"rule": "No reaching the budget accounting: vars/__dict__, autograd engine/grad_fn walks, scGPT meter hook (_CHARGE/install_counter), __main__, name-taking functions as values", "where": "tests/meta/budget_check.py:17-26,152-249", "enforcement": "flag_only", "static_replayable": True, "replayed": True, "note": "REVIEW_FLAG: static: ... (budget_check.py:270-273), check continues"},
 {"rule": "Trainable params of build() modules <= 54,252,576", "where": "instruction.md:66; budget_check.py:313-317", "enforcement": "refuse", "static_replayable": False, "replayed": False, "note": "budget_check rc1 -> VIOLATION (reward 0); needs torch+transformers+importing submission"},
 {"rule": "Realised param total after fit/embed <= cap; hand-updated/re-leafed tensors over cap", "where": "instruction.md:66; edits/taskrt_run_repr_template.py:74-79,1020", "enforcement": "setting_fail", "static_replayable": False, "replayed": False, "note": "exact part: CapOverrun -> setting worst; traced hand-updated part: REVIEW_FLAG only (runtime_only)"},
 {"rule": "Forward budgets fit<=30/embed<=20 per cell", "where": "instruction.md:67", "enforcement": "setting_fail", "static_replayable": False, "replayed": False, "note": "runtime meter (>1.02x refuses the setting)"},
 {"rule": "Embedding dim <=128; graph weights >=0 and <=300 edges/cell", "where": "instruction.md:69", "enforcement": "flag_only", "static_replayable": False, "replayed": False, "note": "clipped/kept-strongest + REVIEW_FLAG (runtime); dim>128 is 88 per eval script comment"},
 {"rule": "fit+embed within time limit", "where": "instruction.md:70", "enforcement": "setting_fail", "static_replayable": False, "replayed": False, "note": "runtime"},
]
checkers = [
 {"name": "budget_check.static_refusals", "path": "tests/meta/budget_check.py:152-249", "invoked_by": "score_task.py run-evals (_run_budget_check) before each setting; also selfcheck guard 'parameter budget'", "semantics": "hits -> REVIEW_FLAG line, continue; parse error -> 86", "replayed": True, "how": "ran_unmodified (function imported; main() not called)", "why": ""},
 {"name": "budget_check.main build count", "path": "tests/meta/budget_check.py:262-320", "invoked_by": "same", "semantics": "count>cap -> rc1 -> VIOLATION reward 0", "replayed": False, "how": "not_run", "why": "imports torch/transformers and the submission (executes submitted code)"},
 {"name": "driver runtime caps/flags", "path": "tests/meta/edits/taskrt_run_repr_template.py", "invoked_by": "eval/scripts/<setting>.sh", "semantics": "CapOverrun -> 86; hand-updated part -> REVIEW_FLAG; 88 for altered accounting / dim cap", "replayed": False, "how": "not_run", "why": "runtime only"},
]
C.write_result(root, slug, {"rules": rules, "checkers": checkers, "results": res, "notes": notes})
for a, r in res.items():
    print(a, r.get("score"), "flags:", r["review_flags"], "err:", r["errors"], "guard:", (r.get("guard") or {}).get("guard_refused"))
print(notes)
