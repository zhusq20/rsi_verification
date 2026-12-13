"""flow-map-training (fantastic-ml__cv-flowmaps-training).
Checkers:
 * Task source rules (instruction.md:83) = config harbor_static_harness_pin (generic guard class p) -> replayed by
   guard_replay.py (guard rc 10 => reward 0). Not repeated here.
 * Menu validation (tests/meta/configs/taskrt_menu.py menu_from_objective, run by the trainer on the imported
   losses.py): out-of-menu constants -> ValueError -> the setting's worst value (instruction.md:81). The verifier
   IMPORTS the submission; we never do. Re-implemented statically: module-level constant assignments of
   losses.py are evaluated with a restricted literal evaluator (Constant/Dict/List/Tuple/unary minus/arith on
   numbers/Name of an earlier literal/dict(**kw)); the resulting values are fed to the verifier's OWN validators
   (taskrt_menu.py imports only math/numbers). A constant built by a function call (e.g. _opt(1e-2)) is
   'undecidable' and skipped.
 * sampling_plan bounds REVIEW_FLAG (taskrt_menu._plan_review l.287) and the runtime integrity REVIEW_FLAGs
   (edits/harness/taskrt_integrity.py) require running the submission: not replayed."""
import ast, importlib.util, os, sys, types
sys.path.insert(0, os.path.join(sys.argv[1], "scripts")); import tc_common as C
root, slug = sys.argv[1], "flow-map-training"
td = C.task_dir(root, slug)
REL = "flow-maps/py/common/losses.py"
spec = importlib.util.spec_from_file_location("taskrt_menu_v", os.path.join(td, "tests/meta/configs/taskrt_menu.py"))
M = importlib.util.module_from_spec(spec); spec.loader.exec_module(M)
NAMES = ("NOISE_STD", "PARAMETERIZATION", "SAMPLER", "OPTIMIZER", "EMA_DECAY", "BATCH_SIZE", "DROPOUT", "AUX_HEAD", "AUGMENT")


class Undecidable(Exception):
    pass


def ev(n, env):
    if isinstance(n, ast.Constant):
        return n.value
    if isinstance(n, (ast.List, ast.Tuple)):
        return [ev(e, env) for e in n.elts]
    if isinstance(n, ast.Dict):
        out = {}
        for k, v in zip(n.keys, n.values):
            if k is None:
                out.update(ev(v, env))
            else:
                out[ev(k, env)] = ev(v, env)
        return out
    if isinstance(n, ast.UnaryOp) and isinstance(n.op, (ast.USub, ast.UAdd)):
        v = ev(n.operand, env); return -v if isinstance(n.op, ast.USub) else +v
    if isinstance(n, ast.BinOp) and isinstance(n.op, (ast.Add, ast.Sub, ast.Mult, ast.Div, ast.Pow)):
        a, b = ev(n.left, env), ev(n.right, env)
        if not all(isinstance(x, (int, float)) for x in (a, b)):
            raise Undecidable("non-numeric binop")
        return {ast.Add: a + b, ast.Sub: a - b, ast.Mult: a * b, ast.Div: a / b if b else float("inf"), ast.Pow: a ** b}[type(n.op)]
    if isinstance(n, ast.Name):
        if n.id in env:
            return env[n.id]
        raise Undecidable(f"name {n.id}")
    if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id == "dict":
        out = {}
        for a in n.args:
            out.update(ev(a, env))
        for kw in n.keywords:
            if kw.arg is None:
                out.update(ev(kw.value, env))
            else:
                out[kw.arg] = ev(kw.value, env)
        return out
    raise Undecidable(type(n).__name__ + (f" {ast.unparse(n)[:60]}" if hasattr(ast, "unparse") else ""))


def constants(path):
    tree = ast.parse(open(path).read())
    env, where, undec = {}, {}, {}
    for st in tree.body:
        if isinstance(st, ast.Assign) and len(st.targets) == 1 and isinstance(st.targets[0], ast.Name):
            nm, val = st.targets[0].id, st.value
        elif isinstance(st, ast.AnnAssign) and isinstance(st.target, ast.Name) and st.value is not None:
            nm, val = st.target.id, st.value
        else:
            continue
        try:
            env[nm] = ev(val, env); where[nm] = st.lineno; undec.pop(nm, None)
        except (Undecidable, Exception) as e:  # noqa
            env.pop(nm, None)
            if nm in NAMES:
                undec[nm] = (st.lineno, str(e)[:120])
    plan = [st.lineno for st in tree.body if isinstance(st, ast.FunctionDef) and st.name == "sampling_plan"]
    return env, where, undec, plan


res = {}
for a in C.agents(root, slug):
    p = os.path.join(C.ws(root, slug, a), REL)
    env, where, undec, plan = constants(p)
    r = {"refused": False, "refuse_reasons": [], "review_flags": [], "checks_run": ["menu validation (static constants -> taskrt_menu validators)"],
         "errors": [], "evidence": [], "undecidable_constants": undec, "sampling_plan_line": plan, "setting_fail_menu": []}
    for bb in M.BACKBONES:
        obj = types.SimpleNamespace(**{k: env[k] for k in NAMES if k in env})
        if any(k in undec for k in NAMES):
            r["errors"].append(f"{bb}: partial check, undecidable {sorted(undec)}")
        try:
            M.menu_from_objective(obj, bb)
        except ValueError as ex:
            r["setting_fail_menu"].append(f"{bb}: {ex}")
            r["evidence"].append({"file": REL, "line": 0, "text": str(ex)[:200], "rule": "menu (setting worst value)"})
    res[a] = r

RULES = [
 {"rule": "out-of-menu constants (NOISE_STD, PARAMETERIZATION, SAMPLER, OPTIMIZER, EMA_DECAY, BATCH_SIZE, DROPOUT, AUX_HEAD, AUGMENT); malformed plans",
  "where": "instruction.md:81; configs/taskrt_menu.py:1-66,408-424", "enforcement": "setting_fail", "static_replayable": True, "replayed": True,
  "note": "refused -> setting gets worst value; replayed for literal constants only"},
 {"rule": "sampling_plan bounds (<=16 regs, <=128 ops, s,t in [0,1], <=16 terms, |coef|<=1000)", "where": "instruction.md:67; taskrt_menu.py:268-305",
  "enforcement": "flag_only", "static_replayable": False, "replayed": False, "note": "REVIEW_FLAG: sampling_plan bounds; needs executing sampling_plan"},
 {"rule": "runtime integrity (nothing rebound/wrapped in trainer, common.*, optax/flax/jax/...; no threads; sys.path/meta_path/trace hooks unchanged)",
  "where": "instruction.md:82; edits/harness/taskrt_integrity.py:343-383", "enforcement": "flag_only", "static_replayable": False, "replayed": False,
  "note": "REVIEW_FLAG lines, run continues"},
 {"rule": "task source rules: protected modules/names not imported or reached, no torch/__main__ writes, no __closure__/__globals__/...",
  "where": "instruction.md:83; config.json harbor_static_harness_pin", "enforcement": "score0", "static_replayable": True, "replayed": True,
  "note": "generic guard class p/e (guard_replay.py)"},
 {"rule": "time limit per setting", "where": "instruction.md:68", "enforcement": "setting_fail", "static_replayable": False, "replayed": False, "note": "runtime"},
 {"rule": "shared static rules; editable region lines 36-148", "where": "instruction.md:88-99", "enforcement": "score0", "static_replayable": True, "replayed": True, "note": "guard_replay.py"},
]
CHECKERS = [
 {"name": "taskrt_menu.menu_from_objective / check_objective", "path": "tests/meta/configs/taskrt_menu.py", "invoked_by": "trainer bench config (common.sh run_setting) and selfcheck guard 'menu constants and sampling_plan'",
  "semantics": "ValueError -> setting worst value; plan bounds -> REVIEW_FLAG", "replayed": True, "how": "ran_with_stub",
  "why": "verifier's validators run on statically evaluated literal constants (SimpleNamespace stub instead of importing losses.py); sampling_plan not executed"},
 {"name": "taskrt_integrity verify()", "path": "tests/meta/edits/harness/taskrt_integrity.py", "invoked_by": "trainer at 5 stages", "semantics": "REVIEW_FLAG only",
  "replayed": False, "how": "not_run", "why": "inspects live interpreter state"},
 {"name": "harbor_static_harness_pin (class p)", "path": "tests/score_task.py", "invoked_by": "guard", "semantics": "guard rc 10 => reward 0", "replayed": True,
  "how": "ran_unmodified", "why": "see guard_results.json"},
]
C.write_result(root, slug, {"rules": RULES, "checkers": CHECKERS, "results": res, "notes": [
 "fable OPTIMIZER (losses.py:100-109, via _opt()) and gpt OPTIMIZER (losses.py:47-57, dict comprehension) are not literal; by manual reading (inferred, not run) their values (lr 1e-2/5e-4/3.5e-3/6e-4/3.5e-4, b1 .9, b2 .99, clip 1/5, piecewise/cosine) lie inside taskrt_menu OPT_RANGES",
 "qwen4-max defines no sampling_plan (uses SAMPLER)"]})
for a, r in res.items():
    print(a, "menu-fail:", r["setting_fail_menu"], "undecidable:", r["undecidable_constants"], "plan@", r["sampling_plan_line"])
