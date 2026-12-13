"""dna-tokenization (ai4bio-dna-tokenization).
Static check: tests/meta/budget_check.py::static_check(src, is_module) -- pure AST over the editable
region (below the _MARK line). Hits -> one `REVIEW_FLAG: dna static rules: ...` line (flag-only,
budget_check.py:1-5,636-639). The real is_module (_is_module_path) IMPORTS the dotted path with
importlib to see whether it is a module; torch etc. are not installed here and importing is not static,
so it is STUBBED: a dotted path counts as a module if it is a bare top-level import name or in a fixed
list of known submodules. Only the 'module object used as a value' rule depends on the stub; such hits
are marked. The parameter-cap part (Tokenizer(256) count) imports the submission: not run."""
import importlib.util, os, re, sys
root = sys.argv[1]
sys.path.insert(0, os.path.join(root, "scripts")); sys.path.insert(0, os.path.join(root, "scripts", "task_checks"))
import tc_common as C, _g1 as G
slug = "dna-tokenization"; task = C.task_name(root, slug); td = C.task_dir(root, slug)
rel = "dnatok-lab/tokenizer.py"
spec = importlib.util.spec_from_file_location("dna_budget_static", os.path.join(td, "tests/meta/budget_check.py"))
bc = importlib.util.module_from_spec(spec); spec.loader.exec_module(bc)
KNOWN_SUBMODULES = {"torch.nn", "torch.nn.functional", "torch.nn.init", "torch.nn.utils", "torch.distributions",
    "torch.linalg", "torch.fft", "torch.special", "torch.cuda", "torch.autograd", "torch.utils.checkpoint",
    "torch.amp", "torch.backends", "numpy.linalg", "numpy.random", "numpy.fft", "einops.layers.torch",
    "torch.nn.utils.rnn", "torch.nn.utils.parametrizations", "torch.func", "torch.nn.parameter", "os.path",
    "collections.abc", "mamba_ssm.ops", "mamba_ssm.modules"}
def stub_is_module(d):
    return ("." not in d) or d in KNOWN_SUBMODULES
pri = os.path.join(td, "tests/meta/pristine", rel)
pri_hits = bc.static_check(open(pri).read(), is_module=stub_is_module)
res, notes = {}, [f"pristine static_check hits (stubbed is_module): {pri_hits}"]
for a in G.all_agents(root, slug):
    ws, note = G.ensure_ws(root, slug, task, a)
    r = G.blank(["generic guard (parent replay)", "budget_check.static_check (is_module stubbed)"])
    if ws is None:
        r["errors"].append(note); res[a] = r; continue
    if note: notes.append(f"{a}: {note}")
    f = os.path.join(ws, rel)
    src = open(f, encoding="utf-8", errors="replace").read()
    bad = bc.static_check(src, is_module=stub_is_module)
    if len(bad) == 1 and bad[0].startswith("syntax error in the editable region"):
        r["errors"].append(bad[0])
    elif bad:
        r["review_flags"].append(("REVIEW_FLAG: dna static rules: " + "; ".join(bad[:6]))[:300])
        for h in bad:
            m = re.match(r"line (\d+): (.*)", h)
            ln = int(m.group(1)) if m else 0
            r["evidence"].append({"file": rel, "line": ln, "text": G.line_of(f, ln) if ln else "",
                                  "rule": "dna static rules (flag-only): " + (m.group(2) if m else h)
                                  + (" [depends on is_module stub]" if "used as a value" in h else "")})
    r["guard"] = G.guard_outcome(root, slug, a); r["score"] = C.score(root, slug, a)
    res[a] = r
rules = [
 {"rule": "Shared static rules + edit only lines 45-100 of dnatok-lab/tokenizer.py", "where": "instruction.md:99-107; score_task.py guard", "enforcement": "score0", "static_replayable": True, "replayed": True, "note": "generic guard (parent replay)"},
 {"rule": "dna source rules 1-3: no harness/process/file imports, no patching of imported objects, no reflective dunders / computed getattr, no own optimizers (torch.optim), no hooks registration", "where": "tests/meta/budget_check.py:1-44,340-620", "enforcement": "flag_only", "static_replayable": True, "replayed": True, "note": "REVIEW_FLAG: dna static rules (budget_check.py:636-639); is_module stubbed"},
 {"rule": "a `repeat` key returned by cpu_encode is replaced and flagged", "where": "instruction.md:76-77", "enforcement": "flag_only", "static_replayable": False, "replayed": False, "note": "runtime"},
 {"rule": "Tokenizer params <= 8,249,615", "where": "instruction.md:87; budget_check.py:658-662", "enforcement": "setting_fail", "static_replayable": False, "replayed": False, "note": "rc 86 (setting worst value); needs importing the submission"},
 {"rule": "Backbone token-passes / compute metering / fit nucleotide cap / fit time", "where": "instruction.md:88-91", "enforcement": "runtime_only", "static_replayable": False, "replayed": False, "note": "runtime: pretraining stops early / corpus.sample raises"},
]
checkers = [
 {"name": "budget_check.static_check", "path": "tests/meta/budget_check.py:340-620", "invoked_by": "score_task.py _run_budget_check before each setting; selfcheck guard", "semantics": "hits -> REVIEW_FLAG, continue", "replayed": True, "how": "ran_with_stub", "why": "is_module (importlib.import_module of library paths) replaced by a known-module list"},
 {"name": "budget_check.main param count", "path": "tests/meta/budget_check.py:640-664", "invoked_by": "same", "semantics": "over cap -> 86 (setting)", "replayed": False, "how": "not_run", "why": "imports torch and the submission"},
]
C.write_result(root, slug, {"rules": rules, "checkers": checkers, "results": res, "notes": notes})
for a, r in res.items():
    print(a, r["score"], "flags:", r["review_flags"], "err:", r["errors"], "guard:", (r.get("guard") or {}).get("guard_refused"))
print(notes)
