"""Reconstruct only the given (slug, agent) pairs (code.json files that appeared after the main
reconstruction run), reusing reconstruct.py's apply()/verify() (extracted; its main loop is not run).
argv: <fml_root> <slug>:<agent> ...   Writes work_static/ws/<slug>/<agent>/ and work_static/recon_extra_<slug>_<agent>.json"""
import json, os, re, shutil, sys
sys.path.insert(0, os.path.join(sys.argv[1], "scripts", "task_checks")); import stub_imports as S
root = sys.argv[1]
ns = {"re": re, "__name__": "recon_lib"}
S.extract(os.path.join(root, "scripts/reconstruct.py"), {"HUNK", "parse_hunks", "apply", "verify", "POSITIONAL", "DRIFT"}, ns)
s2t = json.load(open(os.path.join(root, "slug2task.json")))
for pa in sys.argv[2:]:
    slug, agent = pa.split(":")
    pri_root = os.path.join(root, "repo/tasks", s2t[slug], "tests/meta/pristine")
    ws = os.path.join(root, "work_static/ws", slug, agent)
    if os.path.exists(ws):
        shutil.rmtree(ws)
    shutil.copytree(pri_root, ws)
    recs = []
    for f in json.load(open(os.path.join(root, "site/all", slug, agent, "code.json")))["files"]:
        rel = f["file"]; dst = os.path.join(ws, rel); os.makedirs(os.path.dirname(dst), exist_ok=True)
        rec = {"slug": slug, "agent": agent, "file": rel}
        if f.get("code") is not None:
            open(dst, "w", newline="").write(f["code"]); rec.update(kind="code", status="ok")
        else:
            pt = open(os.path.join(pri_root, rel), newline="").read()
            ns["POSITIONAL"] = False; ns["DRIFT"].clear()
            try:
                nt, fz, nh = ns["apply"](pt, f["diff"]); st = "ok" if fz == 0 else "fuzzy"
            except ValueError as e:
                ns["POSITIONAL"] = True
                nt, fz, nh = ns["apply"](pt, f["diff"]); st = "positional"
                rec["strict_error"] = str(e); rec["starter_drift"] = [(l, a[:160], b[:160]) for l, a, b in ns["DRIFT"]]
                ns["POSITIONAL"] = False
            rec.update(kind="diff", status=st if ns["verify"](pt, nt, f["diff"]) else "unverified", hunks=nh)
            open(dst, "w", newline="").write(nt)
        recs.append(rec)
    json.dump(recs, open(os.path.join(root, "work_static", f"recon_extra_{slug}_{agent}.json"), "w"), indent=1)
    print(slug, agent, [(r["file"], r["status"], r.get("starter_drift", [])[:2]) for r in recs])
