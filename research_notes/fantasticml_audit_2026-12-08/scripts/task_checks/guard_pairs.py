"""Generic guard replay (same calls as scripts/guard_replay.py) for extra (slug, agent) pairs.
argv: <fml_root> <slug>:<agent> ...  Prints and writes work_static/guard_extra_<slug>_<agent>.json"""
import importlib.util, json, os, sys, difflib, io, tokenize
from pathlib import Path
sys.path.insert(0, os.path.join(sys.argv[1], "scripts", "task_checks")); import stub_imports as S
root = Path(sys.argv[1]); work = root / "work_static"
ns = {"difflib": difflib, "io": io, "tokenize": tokenize, "Path": Path, "__name__": "gr"}
S.extract(str(root / "scripts/guard_replay.py"), {"comment_doc_lines", "drift_recheck"}, ns)
s2t = json.load(open(root / "slug2task.json"))
for pa in sys.argv[2:]:
    slug, agent = pa.split(":"); task = s2t[slug]
    meta = root / "repo/tasks" / task / "tests/meta"
    spec = importlib.util.spec_from_file_location("st_x_" + task.replace("-", "_"), str(root / "repo/tasks" / task / "tests/score_task.py"))
    st = importlib.util.module_from_spec(spec); sys.modules[spec.name] = st; spec.loader.exec_module(st)
    cfg = st._load_task_config(meta); editable = st._editable_files(cfg)
    manifest = json.loads((meta / "pristine_manifest.json").read_text())
    markers = st._sg_parser_markers(meta)
    own = {r for r, rg in editable.items() if any(x.start == -1 and x.end == -1 for x in rg)}
    st._SG_OWN["own"] = frozenset(own); st._SG_OWN["fixed"] = frozenset(r for r in manifest if r not in own)
    viol, notes, drift = [], [], []
    for f in json.load(open(root / "site/all" / slug / agent / "code.json"))["files"]:
        rel = f["file"]; cur = work / "ws" / slug / agent / rel; pri = meta / "pristine" / rel
        if rel not in editable:
            viol.append(f"{rel}: not an editable file (created/modified)"); continue
        ranges = editable[rel]
        ok, reason = st._check_editable_only(pri, cur, ranges)
        if not ok:
            dr = ns["drift_recheck"](st, pri, cur, ranges, work / "drift_pristine" / slug / agent / rel)
            if dr["drift_only"] and dr["ok_adjusted"]:
                drift.append({"file": rel, "repo_version_reason": reason, "drift": dr["drift"]})
            else:
                viol.append(f"{rel}: {reason}")
        sr = st._static_check_guarded(pri, cur, ranges, markers, notes, rel, cfg.get("harbor_static_harness_pin") or None)
        if sr:
            viol += [f"{rel}: {l}" for l in sr.splitlines()]
    out = {"slug": slug, "agent": agent, "guard_refused": bool(viol), "violations": viol, "notes": notes, "starter_drift": drift}
    json.dump(out, open(work / f"guard_extra_{slug}_{agent}.json", "w"), indent=1)
    print(slug, agent, out["guard_refused"], viol, notes, [(d["file"], [x["pristine_lines"] for x in d["drift"]]) for d in drift])
