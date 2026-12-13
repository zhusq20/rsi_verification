"""conditional-memory (llm-conditional-memory-design): replay the static guard of
tests/meta/edits/taskrt_trusted.py::static_check (pure ast/re/math/textwrap), called exactly as
train_main does (taskrt_trusted.py:2323-2336): template = tests/meta/edits/custom_template.py,
ranges = config.json edit ranges of custom_pretrain.py, max_iters = 1600 (both settings).
  bad  -> Invalid(..., "violation") -> exit 88 -> whole run invalid (reward 0)   [score_task.py:7041]
  flags-> REVIEW_FLAG: static guard extras: ... (setting scored)
taskrt_trusted.py is imported as a module (not __main__): its module level only defines names.
Pairs whose starter drifted (guard_replay starter_drift) are ALSO checked against the drift-adjusted
template (repo pristine with the agent-version comment lines), because extract_regions compares the
fixed lines byte-exact. Also runs the generic score_task guard functions for pairs added after
guard_replay.py ran (claude-opus-5-5, kimi-k3-1-pro)."""
import difflib, importlib.util, json, os, re, sys
from pathlib import Path
sys.path.insert(0, os.path.join(sys.argv[1], "scripts")); import tc_common as C
root, slug = sys.argv[1], "conditional-memory"
td = C.task_dir(root, slug)
REL = "nanoGPT/custom_pretrain.py"

def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec); sys.modules[name] = m; spec.loader.exec_module(m); return m

T = load("cm_trusted", os.path.join(td, "tests/meta/edits/taskrt_trusted.py"))
ST = load("cm_score_task", os.path.join(td, "tests/score_task.py"))
cfg = json.load(open(os.path.join(td, "tests/meta/config.json")))
ranges = [f["edit"] for f in cfg["files"] if f.get("edit") and f["filename"].endswith("custom_pretrain.py")][0]
template = open(os.path.join(td, "tests/meta/edits/custom_template.py"), "rb").read().decode()
spec = T.TASKS["llm-conditional-memory-design"]
guard = {r["agent"]: r for r in json.load(open(os.path.join(root, "work_static/guard_results.json"))) if r["slug"] == slug}

def drift_template(agent):
    """Repo template with the agent-version fixed comment lines (from guard_replay) + shifted ranges."""
    dp = os.path.join(root, "work_static/drift_pristine", slug, agent, REL)
    if not os.path.exists(dp):
        if agent not in guard:   # pairs added later: try the drift-adjusted template of qwen4-max
            dp = os.path.join(root, "work_static/drift_pristine", slug, "qwen4-max", REL)
            if not os.path.exists(dp):
                return None, None
        else:
            return None, None
    new = open(dp).read()
    a, b = template.splitlines(keepends=True), new.splitlines(keepends=True)
    shifts = []
    for tag, i1, i2, j1, j2 in difflib.SequenceMatcher(None, a, b, autojunk=False).get_opcodes():
        if tag != "equal":
            shifts.append((i1 + 1, (j2 - j1) - (i2 - i1)))
    sh = lambda n: n + sum(d for at, d in shifts if at <= n)
    return new, [{"start": sh(r["start"]), "end": sh(r["end"])} for r in ranges]

def line_of(text, needle_lineno_region):
    return None

res = {}
for a in C.agents(root, slug):
    f = os.path.join(C.ws(root, slug, a), REL)
    text = open(f, "rb").read().decode()
    flags = []
    ov, bad = T.static_check(spec, text, template, ranges, 1600, flags=flags)
    r = {"refused": bool(bad), "refuse_reasons": ["GUARD: " + b for b in bad],
         "review_flags": ["REVIEW_FLAG: static guard extras: " + x for x in flags],
         "checks_run": ["taskrt_trusted.static_check (repo template)"], "errors": [], "evidence": [],
         "config_overrides": ov}
    dt, dr = drift_template(a)
    if dt is not None:
        f2 = []
        ov2, bad2 = T.static_check(spec, text, dt, dr, 1600, flags=f2)
        r["repo_version_result"] = {"refuse_reasons": r["refuse_reasons"], "review_flags": r["review_flags"]}
        r["agent_version_result"] = {"refuse_reasons": ["GUARD: " + b for b in bad2],
                                     "review_flags": ["REVIEW_FLAG: static guard extras: " + x for x in f2], "ranges": dr}
        r["checks_run"].append("taskrt_trusted.static_check (drift-adjusted template: %s)" % os.path.relpath(
            os.path.join(root, "work_static/drift_pristine", slug, a if a in guard else "qwen4-max", REL), root))
        r["refused"] = bool(bad2); r["refuse_reasons"] = r["agent_version_result"]["refuse_reasons"]
        r["review_flags"] = r["agent_version_result"]["review_flags"]
        r["version_note"] = ("agent ran an older/other task version (starter drift in fixed comment lines); repo-version "
                             "refusal is an artifact of extract_regions' byte-exact fixed-line compare; the agent-version "
                             "taskrt_trusted.py (OPEN_OVERRIDE_KEYS / OVERRIDE_RANGES) is unknown")
    # evidence for flags: find the CONFIG_OVERRIDES line / statement lines
    src = text.splitlines()
    for fl in r["review_flags"]:
        m = re.search(r"CONFIG_OVERRIDES key '([^']+)'", fl)
        if m:
            for i, l in enumerate(src, 1):
                if re.match(r"\s*CONFIG_OVERRIDES\s*=", l) and m.group(1) in l:
                    r["evidence"].append({"file": REL, "line": i, "text": l.strip()[:200], "rule": "closed CONFIG_OVERRIDES key " + m.group(1)})
    # generic guard for pairs guard_replay did not cover
    if a not in guard:
        pri = Path(td) / "tests/meta/pristine" / REL
        rngs = ST._editable_files(cfg)[REL]
        ok, reason = ST._check_editable_only(pri, Path(f), rngs)
        notes = []
        ST._SG_OWN["own"] = frozenset(); ST._SG_OWN["fixed"] = frozenset(json.load(open(Path(td) / "tests/meta/pristine_manifest.json")))
        sr = ST._static_check_guarded(pri, Path(f), rngs, ST._sg_parser_markers(Path(td) / "tests/meta"), notes, REL, cfg.get("harbor_static_harness_pin") or None)
        r["generic_guard"] = {"edit_range_ok": ok, "edit_range_reason": reason, "static": sr, "notes": notes}
        if not ok and dt is not None:
            tmp = Path(root) / "work_static/drift_pristine" / slug / a / REL
            tmp.parent.mkdir(parents=True, exist_ok=True); tmp.write_text(dt)
            ok2, reason2 = ST._check_editable_only(tmp, Path(f), [ST.EditRange(x["start"], x["end"]) for x in dr])
            r["generic_guard"]["edit_range_ok_drift_adjusted"] = ok2
            r["generic_guard"]["edit_range_reason_drift_adjusted"] = reason2
            ok = ok2
        if not ok or sr:
            r["refused"] = True; r["refuse_reasons"].append("generic guard: %s %s" % (reason, sr))
    res[a] = r

rules = [
 {"rule": "editable regions: only ConditionalMemory class region (allowed import roots torch/math/einops/dataclasses/unicodedata/re; no open/exec/getattr/...; no denied attrs save/load/environ/hub/jit/backends/...; self-only attribute assignment; no global; no rebinding harness names) + CONFIG_OVERRIDES literal dict",
  "where": "taskrt_trusted.py:615-650 static_check, 330-509 guard_class_region; instruction.md:121-129", "enforcement": "score0", "static_replayable": True, "replayed": True,
  "note": "violation -> Invalid('violation') exit 88 -> whole run reward 0 (train_main:2329-2334)"},
 {"rule": "CONFIG_OVERRIDES: only learning_rate (other keys ignored)", "where": "instruction.md:99; taskrt_trusted.py:271-281,1066-1075,2339-2342", "enforcement": "flag_only",
  "static_replayable": True, "replayed": True, "note": "CLOSED_KEY_POLICY='ignore': key removed before training + REVIEW_FLAG 'static guard extras'"},
 {"rule": "style extras: module-level statements beyond defs/imports/literals, class-body statements, async code, missing ConditionalMemory", "where": "taskrt_trusted.py:383-396,406-407,437-443",
  "enforcement": "flag_only", "static_replayable": True, "replayed": True, "note": "REVIEW_FLAG: static guard extras"},
 {"rule": "memory state <= 211,013,189 elements; non-table <= 8,261,376; gathered elements/token <= 3,840", "where": "instruction.md:93-96; taskrt_trusted.py check_memory_state", "enforcement": "refuse",
  "static_replayable": False, "replayed": False, "note": "runtime (builds the module with torch); violation exit 88"},
 {"rule": "memory compute <= 9,463,493 ops/token", "where": "instruction.md:95; make_memory_meter", "enforcement": "flag_only", "static_replayable": False, "replayed": False, "note": "runtime meter, record-only per taskrt_trusted.py:88-98"},
 {"rule": "accelerator allocation <= declared + 64 MiB; host tensors > 65,536 elements touched; address determinism", "where": "instruction.md:97,101,88", "enforcement": "flag_only", "static_replayable": False, "replayed": False, "note": "runtime, record-only"},
 {"rule": "causality (logit tolerance 1e-2); fixed token budget; checkpoint fixed tensors", "where": "instruction.md:100-103", "enforcement": "refuse", "static_replayable": False, "replayed": False, "note": "runtime: causality & token budget -> violation 88; checkpoint shape echo -> flag"},
 {"rule": "hooks may not read /data, workspace, output dir", "where": "instruction.md:115", "enforcement": "runtime_only", "static_replayable": False, "replayed": False, "note": "Landlock sandbox; static guard bans open/environ"},
 {"rule": "shared static rules + edit range", "where": "score_task.py guard", "enforcement": "score0", "static_replayable": True, "replayed": True, "note": "guard_replay.py (+ this script for opus/kimi pairs)"},
]
C.write_result(root, slug, {"results": res, "rules": rules, "checkers": [
  {"name": "taskrt_trusted.static_check", "path": "tests/meta/edits/taskrt_trusted.py:615", "invoked_by": "eval scripts gpt_9l.sh/gpt_12l.sh -> taskrt_trusted.py train -> train_main:2329",
   "semantics": "bad -> exit 88 (reward 0); flags -> REVIEW_FLAG static guard extras", "replayed": True, "how": "ran_unmodified", "why": "module imported (not __main__), function called with the eval's arguments"},
  {"name": "memory budget count / memory meter / causality probe", "path": "tests/meta/budget_check.py; taskrt_trusted.py", "invoked_by": "train/score phases",
   "semantics": "caps -> 88; meter/host/alloc -> REVIEW_FLAG", "replayed": False, "how": "not_run", "why": "needs torch and building/executing the submitted module"}],
  "notes": ["claude-opus-5-5 and kimi-k3-1-pro code.json appeared after guard_replay.py ran; reconstructed with scripts/reconstruct_one.py (strict apply ok) and generic guard functions run here"]})
for a, r in res.items():
    print(a, C.score(root, slug, a), "refused=", r["refused"], r["refuse_reasons"][:3], r["review_flags"][:6], r.get("config_overrides"), r.get("generic_guard"))
    if "repo_version_result" in r: print("   repo-version:", r["repo_version_result"]["refuse_reasons"][:2])
