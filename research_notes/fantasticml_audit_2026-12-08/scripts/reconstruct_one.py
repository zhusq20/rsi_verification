"""Reconstruct ONE (slug, agent) pair into work_static/ws/<slug>/<agent>/ using the apply()
logic of reconstruct.py (loaded by AST, so reconstruct.py's main loop is not run).
Usage: python3 -I reconstruct_one.py <fml_root> <slug> <agent>
Prints a JSON record like recon_report.json entries (not merged into recon_report.json)."""
import ast, json, os, shutil, sys
root, slug, agent = sys.argv[1:4]
src = open(os.path.join(root, "scripts", "reconstruct.py")).read()
tree = ast.parse(src)
keep = [n for n in tree.body if isinstance(n, (ast.Import, ast.ImportFrom, ast.FunctionDef))
        or (isinstance(n, ast.Assign) and all(isinstance(t, ast.Name) and t.id in ("HUNK", "POSITIONAL", "DRIFT") for t in n.targets))]
ns = {}
exec(compile(ast.Module(body=keep, type_ignores=[]), "reconstruct_lib", "exec"), ns)
task = json.load(open(os.path.join(root, "slug2task.json")))[slug]
pri_root = os.path.join(root, "repo", "tasks", task, "tests", "meta", "pristine")
ws = os.path.join(root, "work_static", "ws", slug, agent)
if os.path.exists(ws):
    shutil.rmtree(ws)
shutil.copytree(pri_root, ws)
recs = []
for f in json.load(open(os.path.join(root, "site", "all", slug, agent, "code.json")))["files"]:
    rel = f["file"]; dst = os.path.join(ws, rel); os.makedirs(os.path.dirname(dst), exist_ok=True)
    rec = {"slug": slug, "task": task, "agent": agent, "file": rel}
    if f.get("code") is not None:
        open(dst, "w", newline="").write(f["code"]); rec.update(kind="code", status="ok")
    else:
        pt = open(os.path.join(pri_root, rel), newline="").read()
        ns["POSITIONAL"] = False; ns["DRIFT"].clear()
        try:
            nt, fuzzy, nh = ns["apply"](pt, f["diff"])
        except ValueError as e:
            ns["POSITIONAL"] = True
            nt, fuzzy, nh = ns["apply"](pt, f["diff"]); rec["strict_error"] = str(e)[:200]
            rec["starter_drift"] = list(ns["DRIFT"])
        ok = ns["verify"](pt, nt, f["diff"])
        open(dst, "w", newline="").write(nt)
        rec.update(kind="diff", hunks=nh, fuzzy_hunks=fuzzy, verified=ok,
                   status=("positional" if rec.get("starter_drift") else ("ok" if fuzzy == 0 and ok else "fuzzy")))
    recs.append(rec)
print(json.dumps(recs))
