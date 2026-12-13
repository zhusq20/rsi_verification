"""diffusion-solvers (fantastic-ml__cv-diffsolver-multistep-update).
Static check of the verifier: driver.check_region_size / flag_region_size (tests/meta/edits/driver.py:596-618,
called from run_distill l.622 and run_sample l.727 in the untrusted driver taskrt_solverun.py). driver.py imports
torch/numpy/taskrt_core, so the two pure functions are RE-IMPLEMENTED verbatim (bytes find/count only).
Semantics: missing/repeated markers -> BudgetError -> driver rc 3 -> cause_of 3 = VIOLATION (88: whole run invalid,
ffhq64-nfe3.sh:47-58); region > MAX_REGION_BYTES=65536 -> REVIEW_FLAG only (never refused).
Also reproduces the eval script's WANTS_EMS ast parse (ffhq64-nfe3.sh:179-182) for information (not a check)."""
import ast, os, sys
sys.path.insert(0, os.path.join(sys.argv[1], "scripts")); import tc_common as C
root, slug = sys.argv[1], "diffusion-solvers"
REL = "diff-sampler/custom_solver.py"
MAX_REGION_BYTES = 65536
B, E = "# ----- BEGIN EDITABLE REGION -----", "# ----- END EDITABLE REGION -----"


def check_region_size(path):
    text = open(path, "rb").read()
    b, e = text.find(B.encode()), text.find(E.encode())
    if b < 0 or e < b or text.count(B.encode()) != 1 or text.count(E.encode()) != 1:
        raise ValueError("custom_solver.py: the editable-region markers are missing or repeated")
    return e - (b + len(B)), text[:b].count(b"\n") + 1, text[:e].count(b"\n") + 1


res = {}
for a in C.agents(root, slug):
    p = os.path.join(C.ws(root, slug, a), REL)
    r = {"refused": False, "refuse_reasons": [], "review_flags": [], "checks_run": ["check_region_size (reimplemented)"],
         "errors": [], "evidence": []}
    try:
        size, lb, le = check_region_size(p)
        r["region_bytes"] = size; r["region_lines"] = [lb, le]
        if size > MAX_REGION_BYTES:
            r["review_flags"].append(f"REVIEW_FLAG: editable region size: {size} bytes of source > {MAX_REGION_BYTES}")
            r["evidence"].append({"file": REL, "line": lb, "text": f"region lines {lb}-{le}, {size} bytes", "rule": "editable region size"})
    except ValueError as ex:
        r["refused"] = True; r["refuse_reasons"].append(str(ex))
    t = ast.parse(open(p).read())
    r["wants_ems"] = any(isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)) and n.name == "sample"
                         and "ems" in [x.arg for x in n.args.args + n.args.kwonlyargs] for n in t.body)
    r["file_bytes"] = os.path.getsize(p)
    res[a] = r

RULES = [
 {"rule": "editable region > 65,536 bytes of source (fitted numbers belong in distill())", "where": "instruction.md:96-97; driver.py:596-618",
  "enforcement": "flag_only", "static_replayable": True, "replayed": True, "note": "REVIEW_FLAG: editable region size"},
 {"rule": "fitted numbers embedded in source count against the distill() parameter cap", "where": "instruction.md:128",
  "enforcement": "flag_only", "static_replayable": False, "replayed": True,
  "note": "no code counts embedded literals against the cap; the only enforcement is the 64 KiB region-size REVIEW_FLAG (observed in driver.py:593-618)"},
 {"rule": "editable-region markers present exactly once", "where": "driver.py:603-609", "enforcement": "refuse", "static_replayable": True,
  "replayed": True, "note": "BudgetError -> rc 3 -> VIOLATION (whole run invalid)"},
 {"rule": "<= nfe evaluations per image per batch", "where": "instruction.md:122; driver.py:831-835", "enforcement": "setting_fail",
  "static_replayable": False, "replayed": False, "note": "CapOverrun rc 6 -> setting worst; uneven nfe per batch REVIEW_FLAG (runtime)"},
 {"rule": "distill() <= MAX_DISTILL_PARAMS numbers, non-empty dict with identifier keys", "where": "instruction.md:123,137; driver.py:565-590",
  "enforcement": "setting_fail", "static_replayable": False, "replayed": False, "note": "runtime"},
 {"rule": "no sourceless .pyc in diff-sampler; package tree unmodified during phases", "where": "instruction.md:137; ffhq64-nfe3.sh:166,185,215",
  "enforcement": "refuse", "static_replayable": False, "replayed": False, "note": "VIOLATION; .pyc files not published on the site"},
 {"rule": "denoise refuses fp32=/rows= while sampling; driver functions not rebound; network only via denoise", "where": "instruction.md:137",
  "enforcement": "refuse", "static_replayable": False, "replayed": False, "note": "runtime BudgetError -> rc 3 VIOLATION; rebinding also covered by generic guard class (e)"},
 {"rule": "time limit (sampling + FID; fitting cap)", "where": "instruction.md:95,124", "enforcement": "setting_fail", "static_replayable": False, "replayed": False, "note": "runtime"},
 {"rule": "shared static rules; editable region lines 74-84", "where": "instruction.md:142-153; config.json", "enforcement": "score0",
  "static_replayable": True, "replayed": True, "note": "guard_replay.py"},
]
CHECKERS = [{"name": "driver.check_region_size/flag_region_size", "path": "tests/meta/edits/driver.py:596-618 (= workspace diff-sampler/taskrt_solverun.py)",
             "invoked_by": "taskrt_solverun.py run_distill/run_sample (untrusted driver, per setting); config harbor_selfcheck_guards 'editable-region markers'",
             "semantics": "markers missing/repeated -> rc 3 VIOLATION (run invalid); size > 65536 -> REVIEW_FLAG", "replayed": True, "how": "reimplemented",
             "why": "driver.py imports torch/taskrt_core; logic is 8 lines of bytes ops, copied verbatim"}]
C.write_result(root, slug, {"rules": RULES, "checkers": CHECKERS, "results": res, "notes": []})
for a, r in res.items():
    print(a, r["refused"], r.get("region_bytes"), r.get("region_lines"), r["review_flags"], r["wants_ems"], r["file_bytes"])
