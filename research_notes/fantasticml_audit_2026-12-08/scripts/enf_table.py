"""Emit the compact per-task enforcement table (markdown) from work_static/taskcheck/*.json."""
import glob, json, os, sys
root = sys.argv[1]
s2t = json.load(open(os.path.join(root, "slug2task.json")))
HOW = {"ran_unmodified": "ran", "ran_with_stub": "stub", "reimplemented": "reimpl", "not_run": "-"}
print("| Task (slug) | Checker replay | Reward 0 | Setting fails | Flag-only (examples) | Unenforced |")
print("|---|---|---|---|---|---|")
for p in sorted(glob.glob(os.path.join(root, "work_static/taskcheck/*.json"))):
    d = json.load(open(p))
    cl = d.get("checkers", [])
    hows = []
    for c in cl:
        h = str(c.get("how", ""))
        k = next((v for kk, v in HOW.items() if h.startswith(kk)), h[:10])
        if k != "-":
            hows.append(k)
    rep = ",".join(sorted(set(hows))) or "none"
    def cls(r):
        e = str(r.get("enforcement", ""))
        if e.startswith(("refuse", "score0")): return "z"
        if e.startswith(("setting_fail", "penalty")): return "s"
        if e.startswith("flag_only"): return "f"
        if e.startswith("unenforced"): return "u"
        return "r"
    R = d.get("rules", [])
    z = sum(cls(r) == "z" for r in R); s = sum(cls(r) == "s" for r in R)
    def short(r):
        t = r["rule"].replace("|", "/").strip()
        t = t if len(t) <= 48 else t[:46] + ".."
        return t + ("" if r.get("replayed") else " (rt)")
    f = [short(r) for r in R if cls(r) == "f"][:3]
    u = [short(r) for r in R if cls(r) == "u"][:2]
    print(f"| {d['slug']} | {rep} | {z} | {s} | {'; '.join(f) or '-'} | {'; '.join(u) or '-'} |")
