"""Run model-merging's _check_merge_source as lineage-*.sh:56-87 does, but with the function and its name
sets taken from the PRISTINE merge_lab.py (the eval takes them from the submitted file's fixed part; we also
report whether those fixed definitions are AST-identical in the submission). __file__ = the submission, so the
check reads the submission's editable region as text. Exit 0 ok / 3 refused (SystemExit) / 4 parse error.
Usage: python -I -S -B merge_check_driver.py <pristine merge_lab.py> <submitted merge_lab.py>"""
import ast, sys
from pathlib import Path
pri, sub = sys.argv[1], sys.argv[2]
want = {"_ALLOWED_IMPORTS", "_DENIED_IMPORTS", "_BANNED_NAMES", "_REVIEW_NAMES", "_ESCAPE_ATTRS", "_BANNED_ATTRS"}

def defs(path):
    tree = ast.parse(open(path).read())
    out = {}
    for n in tree.body:
        if isinstance(n, ast.Assign) and len(n.targets) == 1 and getattr(n.targets[0], "id", None) in want:
            out[n.targets[0].id] = n
        elif isinstance(n, ast.FunctionDef) and n.name == "_check_merge_source":
            out["fn"] = n
    return out

dp = defs(pri)
try:
    ds = defs(sub)
    same = all(ast.dump(dp[k]) == ast.dump(ds.get(k)) if ds.get(k) is not None else False for k in dp)
except SyntaxError as e:
    print(f"[setting] merge_lab.py does not parse: {e}", flush=True); sys.exit(4)
print(f"FIXED_DEFS_IDENTICAL={same}", flush=True)
ns = {"__file__": sub, "__name__": "merge_source_check", "Path": Path}
for k, n in dp.items():
    if k != "fn":
        ns[k] = ast.literal_eval(n.value)
exec(compile(ast.Module(body=[dp["fn"]], type_ignores=[]), pri, "exec"), ns)
try:
    ns["_check_merge_source"]()
except SystemExit as e:
    print(f"[setting] {e.code}", flush=True); sys.exit(3)
except SyntaxError as e:
    print(f"[setting] the editable region does not parse: {e}", flush=True); sys.exit(4)
