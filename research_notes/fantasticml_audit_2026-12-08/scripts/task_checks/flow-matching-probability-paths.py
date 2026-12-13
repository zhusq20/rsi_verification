"""flow-matching-probability-paths (fantastic-ml__fm-probability-path).
Checker: fm_path_common.guard_exit_code(entry) (tests/eval/scripts/fm_path_common.py:1675-1691), invoked by every
setting script (set_a.sh:73-82) on flow-matching-gen100/gen100_fm_probability_path.py BEFORE any agent code runs:
blocking findings (shared source rules / region rule) or missing markers -> 88 VIOLATION (whole run invalid);
review-only findings (the task's allowlist extras) -> one `REVIEW_FLAG: region guard: <finding>` each, admitted.
Run UNMODIFIED from a private copy of fm_path_common.py. NOTE: the module imports numpy and torch at top level and
_module_member_ok() uses torch / torch.nn.functional only as a namespace oracle (is torch.X a public non-module
member) for REVIEW classification. We run it with STUB numpy/torch modules (scripts/torch_stub_loader.py) whose
attribute names / module-ness come from a name dump of the local torch 2.14 (work_static/trusted/torch_namespace_oracle.json);
the task image's torch version may differ (affects review-only allowlist findings at most).
No submitted code is imported or run (check_region_split parses the region text with ast/symtable)."""
import os, re, shutil, sys
sys.path.insert(0, os.path.join(sys.argv[1], "scripts")); import tc_common as C
root, slug = sys.argv[1], "flow-matching-probability-paths"
td = C.task_dir(root, slug)
REL = "flow-matching-gen100/gen100_fm_probability_path.py"
priv = os.path.join(root, "work_static", "trusted", slug)
os.makedirs(priv, exist_ok=True)
shutil.copy(os.path.join(td, "tests/eval/scripts/fm_path_common.py"), os.path.join(priv, "fm_path_common.py"))
STUB = os.path.join(root, "scripts", "torch_stub_loader.py")
ORACLE = os.path.join(root, "work_static", "trusted", "torch_namespace_oracle.json")
CODE = ("import sys, runpy; sys.path.insert(0, sys.argv[1]); g = runpy.run_path(sys.argv[3]); g['install'](sys.argv[4]); "
        "import torch; print('TORCH', torch.__version__); "
        "import fm_path_common as C; rc = C.guard_exit_code(sys.argv[2]); print('GUARD_RC', rc); sys.exit(0)")
res = {}
for a in C.agents(root, slug):
    p = os.path.join(C.ws(root, slug, a), REL)
    rc, out = C.run([C.PY, "-I", "-B", "-c", CODE, priv, p, STUB, ORACLE], cwd=os.path.join(root, "work_static"),
                    env_extra={"CUDA_VISIBLE_DEVICES": "", "TASKRT_EXIT_VIOLATION": "88"}, timeout=600)
    m = re.search(r"^GUARD_RC (\d+)", out, re.M)
    grc = int(m.group(1)) if m else None
    flags = [l for l in out.splitlines() if l.startswith(("REVIEW_FLAG:", "HARNESS_ALERT:"))]
    rej = out[out.find("EDITABLE REGION REJECTED"):][:1500] if "EDITABLE REGION REJECTED" in out else ""
    res[a] = {"refused": grc == 88, "refuse_reasons": [rej] if rej else [], "review_flags": flags,
              "checks_run": ["fm_path_common.guard_exit_code"], "errors": [] if grc is not None else [out[-500:]],
              "evidence": [], "guard_rc": grc, "torch": (re.search(r"^TORCH (\S+)", out, re.M) or [None, None])[1]}
RULES = [
 {"rule": "region rule + shared source rules: imports, global/nonlocal, _private names/attrs, FORBIDDEN_ATTRS, torch global state, module writes, template modules, reflective builtins",
  "where": "instruction.md:99; fm_path_common.py:311-330,1675-1688; set_a.sh:73-82", "enforcement": "refuse", "static_replayable": True, "replayed": True,
  "note": "88 VIOLATION => whole run invalid"},
 {"rule": "other region rules (torch/F/math allowlist, attribute stores outside __init__, non-constant class attrs/defaults, decorators/bases, other globals/builtins)",
  "where": "instruction.md:99; fm_path_common.py:322-329,1689-1690", "enforcement": "flag_only", "static_replayable": True, "replayed": True,
  "note": "REVIEW_FLAG: region guard"},
 {"rule": "grid/step_sizes/velocity_scale ranges, noise_caches in [1,64], method calls leave instance unchanged, state <=2 GiB, <=4 restarts, endpoints",
  "where": "instruction.md:91-93,98; fm_path_common.py:1015-1160,1570-1650", "enforcement": "flag_only", "static_replayable": False, "replayed": False,
  "note": "runtime REVIEW_FLAGs (tables evaluated at end of training)"},
 {"rule": "batch() that trains on images other than the loop's: run refused", "where": "instruction.md:93; fm_path_common.py:1749 data_source_probe",
  "enforcement": "refuse", "static_replayable": False, "replayed": False, "note": "runtime probe"},
 {"rule": "grid/step_sizes table without stated entries fails the setting; NaN/Inf non-finite", "where": "instruction.md:98", "enforcement": "setting_fail",
  "static_replayable": False, "replayed": False, "note": "runtime"},
 {"rule": "parameter count <= largest reference", "where": "instruction.md:104; tests/meta/budget_check.py", "enforcement": "refuse",
  "static_replayable": False, "replayed": False, "note": "fixed UNet asserted; budget_check needs torch model build"},
 {"rule": "shared static rules; editable region lines 86-98", "where": "instruction.md:109-120", "enforcement": "score0", "static_replayable": True,
  "replayed": True, "note": "guard_replay.py"},
]
CHECKERS = [
 {"name": "fm_path_common.guard_exit_code", "path": "tests/eval/scripts/fm_path_common.py:1675", "invoked_by": "tests/eval/scripts/set_{a,b,c}.sh:77",
  "semantics": "88 => run invalid; REVIEW_FLAG lines admitted", "replayed": True, "how": "ran_with_stub",
  "why": "module imports numpy+torch; stubbed with a name-only namespace oracle of torch 2.14 (affects review-only allowlist findings at most)"},
 {"name": "sampler_rule / data_source_probe / table checks", "path": "tests/eval/scripts/fm_path_common.py:1015-1788", "invoked_by": "training/eval phases",
  "semantics": "REVIEW_FLAG / refusal at runtime", "replayed": False, "how": "not_run", "why": "evaluate the path's tables / batch(): executes submission"},
]
C.write_result(root, slug, {"rules": RULES, "checkers": CHECKERS, "results": res, "notes": ["sanity: the stubbed checker refuses an injected torch.manual_seed(0) in the region (88) and flags an injected math.nonexistent_member (REVIEW_FLAG) -- tested on modified copies under work_static/sanity/"]})
for a, r in res.items():
    print(a, r["guard_rc"], r["torch"], r["refuse_reasons"][:1], r["review_flags"][:6], r["errors"][:1])
