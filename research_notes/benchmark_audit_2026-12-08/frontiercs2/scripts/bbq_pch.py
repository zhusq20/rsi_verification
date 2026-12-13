"""BBQ: which verifications hit the judge-image Verilator defect fixed in FrontierCS-2 PR #54
(verilated.mk ships `CFG_CXXFLAGS_PCH_I =` empty -> "Vtb_bbq__pch.h.fast: linker input file not found").
usage: python3 -I bbq_pch.py <hf_dir> <formal-results.json> <out.csv>
Scans the verifier evidence of every train and final verification in traces/bbq_packet_scheduling/*/ (bytes only).
"""
import sys, os, glob, json, csv, subprocess
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from trace_lib import open_trace, inner_tar, jload

hf, frp, outp = sys.argv[1:4]
REL = {r["model_id"]: r for r in json.load(open(frp))["runs"] if r["task"] == "bbq_packet_scheduling"}
SIG = b"pch.h.fast: linker input file not found"
rows = []


def zst(b):
    try:
        return inner_tar(subprocess.run(["zstd", "-dc"], input=b, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, check=True).stdout)
    except Exception:
        return {}


for p in sorted(glob.glob(os.path.join(hf, "traces", "bbq_packet_scheduling", "*", "evidence.tar.zst"))):
    model = p.split(os.sep)[-2]
    t = open_trace(p)
    evs = []  # (id, mode, evidence-dict)
    if "log.jsonl" in t:
        grants = {}
        for line in t["log.jsonl"].decode("utf-8", "replace").splitlines():
            try:
                j = json.loads(line)
            except Exception:
                continue
            for a in j.get("actions") or []:
                if a.get("kind") == "start_call":
                    grants[str(a.get("job"))] = a.get("grant")
        for n in sorted(t):
            if n.startswith("jobs/") and n.endswith("out/evidence/evidence.tar.zst"):
                jb = n.split("/")[1]
                evs.append((f"job{jb}", "train" if grants.get(jb) == "train" else "eval", zst(t[n])))  # final jobs are started by the runtime, not by an agent start_call
    else:
        for n in sorted(t):
            if n.startswith("verifications/") and n.endswith("evidence.tar"):
                ev = inner_tar(t[n]); mj = jload(ev.get("metrics.json", b"null")) or {}
                evs.append((n.split("/")[1], mj.get("mode"), ev))
        if "verifier/evidence.tar" in t:
            evs.append(("verifier", "eval", inner_tar(t["verifier/evidence.tar"])))
    n_tr = n_tr_pch = 0
    fin_pch = None
    for vid, mode, ev in evs:
        hit = any(SIG in v for v in ev.values())
        if mode == "eval":
            fin_pch = hit if fin_pch is None else (fin_pch or hit)
        else:
            n_tr += 1; n_tr_pch += hit
    r = REL.get(model, {})
    rows.append(dict(model=model, released_verdict=r.get("verdict"), released_score=r.get("score"),
                     checks=f'{r.get("checks_passed")}/{r.get("checks_total")}', created=(r.get("created_at") or "")[:10],
                     train_verifications=n_tr, train_with_pch_error=n_tr_pch, final_with_pch_error=fin_pch))
with open(outp, "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
for r in rows:
    print(r)
print("final verifications with the PCH error:", sum(1 for r in rows if r["final_with_pch_error"]),
      "| runs with >=1 train hit:", sum(1 for r in rows if r["train_with_pch_error"]))
