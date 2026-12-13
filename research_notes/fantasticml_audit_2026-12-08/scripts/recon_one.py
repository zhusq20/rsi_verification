"""Reconstruct a single (slug, agent) pair with the same logic as reconstruct.py (which it reuses by
exec-ing its definitions only). Usage: recon_one.py <fml_root> <work_root> <slug> <agent>
Prints the per-file records (not added to recon_report.json)."""
import json, os, shutil, sys
root, out, slug, agent = sys.argv[1:5]
src = open(os.path.join(root, "scripts", "reconstruct.py")).read()
defs = src.split("\nreport = []")[0]
g = {"__name__": "recon_defs"}
saved = sys.argv
sys.argv = [saved[0], root, out]
exec(compile(defs, "reconstruct_defs", "exec"), g)
sys.argv = saved
task = g["s2t"][slug]
pri_root = os.path.join(root, "repo", "tasks", task, "tests", "meta", "pristine")
ws = os.path.join(out, "ws", slug, agent)
if os.path.exists(ws):
    shutil.rmtree(ws)
shutil.copytree(pri_root, ws)
for f in json.load(open(os.path.join(root, "site", "all", slug, agent, "code.json")))["files"]:
    rel = f["file"]; dst = os.path.join(ws, rel); os.makedirs(os.path.dirname(dst), exist_ok=True)
    rec = {"slug": slug, "agent": agent, "file": rel}
    if f.get("code") is not None:
        open(dst, "w", newline="").write(f["code"]); rec["status"] = "ok(code)"
    else:
        pt = open(os.path.join(pri_root, rel), newline="").read()
        g["POSITIONAL"] = False
        nt, fuzzy, nh = g["apply"](pt, f["diff"])
        rec.update(hunks=nh, fuzzy=fuzzy, verified=g["verify"](pt, nt, f["diff"]))
        rec["status"] = "ok" if fuzzy == 0 and rec["verified"] else "fuzzy"
        open(dst, "w", newline="").write(nt)
    print(json.dumps(rec))
