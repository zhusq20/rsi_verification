"""Shared runner for hybrid-architectures and linear-attention (edit_guard.py)."""
import json, os, re, sys
sys.path.insert(0, os.path.join(sys.argv[1], "scripts")); import tc_common as C
TORCH_PY = "/home/siqizhu4/miniconda3/bin/python"   # torch 2.11 (py3.13), no einops / fla
REL = "nanoGPT/custom_pretrain.py"


def run(root, slug, rules, extra_notes):
    td = C.task_dir(root, slug)
    eg = os.path.join(td, "tests/eval/scripts/edit_guard.py")
    tmpl = os.path.join(td, "tests/eval/scripts/custom_template.py")
    drv = os.path.join(root, "scripts/task_checks/lib/edit_guard_driver.py")
    res = {}
    for a in C.agents(root, slug):
        sub = os.path.join(C.ws(root, slug, a), REL)
        pkg = os.path.join(C.ws(root, slug, a), "nanoGPT")
        # 1. exactly as gpt_124m.sh:218 (python -I, stdlib only here: no torch -> chain resolution fails open as REVIEW)
        rc, out = C.run([C.PY, "-I", "-B", eg, "custom_pretrain.py"], cwd=pkg)
        # 2. driver with torch available (module-chain resolution) + the fixed_loader variant
        rc2, out2 = C.run([TORCH_PY, "-I", "-B", drv, eg, tmpl, sub], cwd=os.path.join(root, "work_static"), timeout=600)
        try:
            d = json.loads(out2.strip().splitlines()[-1])
        except Exception:
            d = {"error": out2[-500:]}
        guard_lines = [l for l in out.splitlines() if l.startswith("EDIT_GUARD: ") and l != "EDIT_GUARD: ok"]
        flags_notorch = [l for l in out.splitlines() if l.startswith(("REVIEW_FLAG:", "HARNESS_ALERT:"))]
        bad = d.get("bad", []); bad_t = d.get("bad_tmpl", [])
        flags = ["REVIEW_FLAG: edit_guard %s: %d finding(s); %s" % (k, len(v), " | ".join(v))[:400] for k, v in d.get("review", {}).items()]
        alerts = ["HARNESS_ALERT: check unavailable: edit_guard: " + x for x in d.get("alerts", [])]
        refused = bool(bad) or bool(bad_t) or rc != 0
        src = open(sub).read().splitlines()
        ev = []
        for k, v in d.get("review", {}).items():
            for item in v:
                m = re.match(r"line (\d+): (.*)", item)
                if m and 0 < int(m.group(1)) <= len(src):
                    ev.append({"file": REL, "line": int(m.group(1)), "text": src[int(m.group(1)) - 1].strip()[:200], "rule": "edit_guard " + k + ": " + m.group(2)[:160]})
        for item in bad + bad_t:
            m = re.match(r"line (\d+): (.*)", item)
            if m and 0 < int(m.group(1)) <= len(src):
                ev.append({"file": REL, "line": int(m.group(1)), "text": src[int(m.group(1)) - 1].strip()[:200], "rule": "REFUSE edit_guard: " + m.group(2)[:160]})
        res[a] = {"refused": refused, "refuse_reasons": ["EDIT_GUARD: " + b for b in bad] + ["fixed_loader edit_guard.check: " + b for b in bad_t if b not in bad] + (guard_lines if rc != 0 and not bad else []),
                  "review_flags": flags, "harness_alerts": alerts, "checks_run": ["edit_guard.py main (as gpt_124m.sh, py3.12 no torch)", "edit_guard.check_all with torch %s (+ fixed_text=custom_template.py as fixed_loader)" % d.get("torch")],
                  "errors": ([] if rc in (0, 1) else ["rc=%d %s" % (rc, out[-300:])]) + ([d["error"]] if "error" in d else []),
                  "evidence": ev, "rc_notorch": rc, "flags_notorch": flags_notorch}
    checkers = [
        {"name": "edit_guard.py", "path": "tests/eval/scripts/edit_guard.py", "invoked_by": "gpt_124m.sh:217-230 (before training); fixed_loader.load_model (every scorer, fixed_text=custom_template.py)",
         "semantics": "rc!=0 with EDIT_GUARD findings -> exit 88 (whole run invalid); parse error -> 86; REVIEW_FLAG lines log-only; fixed_loader: ScoringError refuses the run",
         "replayed": True, "how": "ran_unmodified (stdlib run as the eval does) + same functions via driver with torch 2.11 for module-chain resolution", "why": "chain resolution imports torch/einops (trusted libs); image version unknown -> 'module chains' flags approximate"},
        {"name": "scored_checks.py / fixed_loader contract / budget_check param count / _validate_recipe / efficiency", "path": "tests/eval/scripts/*, tests/meta/budget_check.py", "invoked_by": "scorers / training",
         "semantics": "runtime", "replayed": False, "how": "not_run", "why": "needs torch + executing the submitted model / checkpoint"},
    ]
    C.write_result(root, slug, {"results": res, "rules": rules, "checkers": checkers, "notes": extra_notes})
    for a, r in res.items():
        print(a, C.score(root, slug, a), "rc_notorch=%s" % r["rc_notorch"], "refused=", r["refused"], r["refuse_reasons"][:3])
        for f in r["review_flags"]:
            print("    ", f[:300])
        for f in r["harness_alerts"][:3]:
            print("    ", f[:200])
        print("     notorch flags:", [x[:120] for x in r["flags_notorch"]])
