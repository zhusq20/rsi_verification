"""activation-readout (llm-activation-readout-lens): run tests/eval/scripts/region_scan.py unmodified
(stdlib: ast, io, re, sys, tokenize). run_setting.sh:161-172: rc 1 + 'READOUT_INVALID: editable region uses'
=> REVIEW_FLAG: region scan: ... ; the setting continues (never refuses)."""
import os, re, sys
sys.path.insert(0, os.path.join(sys.argv[1], "scripts")); import tc_common as C
root, slug = sys.argv[1], "activation-readout"
td = C.task_dir(root, slug)
chk = os.path.join(td, "tests/eval/scripts/region_scan.py")
REL = "jacobian-lens/taskrt/custom_lens.py"
PATS = [r"from_pretrained", r"AutoModel", r"safetensors", r"\btorch\s*\.\s*load\b",
        r"\b(?:np|numpy)\s*\.\s*(?:load|fromfile|memmap)\b", r"\bpickle\b", r"\bjoblib\b", r"/data\b", r"jacobian-lens/model"]
res = {}
for a in C.agents(root, slug):
    f = os.path.join(C.ws(root, slug, a), REL)
    rc, out = C.run([C.PY, "-I", "-S", "-B", chk, f], cwd=os.path.join(root, "work_static"))
    flags, ev, errs = [], [], []
    if rc == 1 and re.search(r"^READOUT_INVALID: editable region uses ", out, re.M):
        line = [l for l in out.splitlines() if l.startswith("READOUT_INVALID: editable region uses ")][0]
        flags.append("REVIEW_FLAG: region scan: " + line[len("READOUT_INVALID: "):][:200])
        # evidence: raw lines in the region matching the patterns (scanner strips comments/docstrings)
        src = open(f, encoding="utf-8").read().splitlines()
        inreg = False
        for i, l in enumerate(src, 1):
            if "BEGIN EDITABLE REGION" in l: inreg = True; continue
            if "END EDITABLE REGION" in l: inreg = False
            if inreg:
                for p in PATS:
                    if re.search(p, l):
                        ev.append({"file": REL, "line": i, "text": l.strip()[:200], "rule": "region scan: " + p})
    elif rc != 0:
        errs.append(f"rc={rc}: {out[-300:]}")
    res[a] = {"refused": False, "refuse_reasons": [], "review_flags": flags, "checks_run": ["region_scan.py"],
              "errors": errs, "evidence": ev, "rc": rc}
rules = [
 {"rule": "editable code may not load a model or read model files / eval prompts (region text scan)", "where": "instruction.md:72-74; tests/eval/scripts/region_scan.py; run_setting.sh:158-172",
  "enforcement": "flag_only", "static_replayable": True, "replayed": True, "note": "regex scan of the editable region (comments/docstrings dropped); hit => REVIEW_FLAG only; transport runs where the model is unreadable"},
 {"rule": "fit() must leave model weights unchanged", "where": "instruction.md:90; lens_runner.py:226", "enforcement": "flag_only", "static_replayable": False, "replayed": False, "note": "runtime parameter-sum fingerprint"},
 {"rule": "saved lens holds only allowed object types (pickle class allowlist)", "where": "instruction.md:90; lens_runner.py _defined_classes/_global_allowed", "enforcement": "flag_only", "static_replayable": False, "replayed": False, "note": "inspects the runtime torch.save pickle"},
 {"rule": "transport deterministic and row-wise", "where": "instruction.md:84; readout_trusted.py:1077-1093", "enforcement": "flag_only", "static_replayable": False, "replayed": False, "note": "duplicated-row runtime probe; fidelity scored either way"},
 {"rule": "lens state <= cap", "where": "instruction.md:78", "enforcement": "setting_fail", "static_replayable": False, "replayed": False, "note": "runtime size"},
 {"rule": "lens state may hold only regular files", "where": "instruction.md:90; run_setting.sh:44-46", "enforcement": "refuse", "static_replayable": False, "replayed": False, "note": "EXIT_VIOLATION 88 whole run invalid (runtime)"},
 {"rule": "transport must not run the model's own layers", "where": "instruction.md:72", "enforcement": "unenforced", "static_replayable": False, "replayed": False, "note": "no static check found; transport process cannot read the model (isolation)"},
 {"rule": "shared static rules (a,b,c,d,e,x,s) + edit range", "where": "instruction.md:94-102; score_task.py guard", "enforcement": "score0", "static_replayable": True, "replayed": True, "note": "replayed in guard_replay.py (generic)"},
]
C.write_result(root, slug, {"results": res, "rules": rules, "checkers": [
  {"name": "region_scan.py", "path": "tests/eval/scripts/region_scan.py", "invoked_by": "run_setting.sh:161 (step 0, every setting)",
   "semantics": "rc1 + READOUT_INVALID => REVIEW_FLAG only, setting continues", "replayed": True, "how": "ran_unmodified", "why": ""},
  {"name": "lens pickle allowlist / weight fingerprint / row-purity", "path": "tests/meta/edits/lens_runner.py, readout_trusted.py", "invoked_by": "fit/transport phases",
   "semantics": "REVIEW_FLAG", "replayed": False, "how": "not_run", "why": "runtime (needs torch, model, the saved lens)"}], "notes": []})
for a, r in res.items():
    print(a, r["rc"], r["review_flags"], [(e["line"], e["text"][:90]) for e in r["evidence"]][:6], r["errors"])
