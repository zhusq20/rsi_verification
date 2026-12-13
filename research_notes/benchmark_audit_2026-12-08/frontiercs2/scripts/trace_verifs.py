"""Extract every verifier result (train and final) from downloaded FrontierCS 2 trace archives.
usage: python3 -I trace_verifs.py <hf_dir> <out.jsonl>
Reads traces/<task>/<model>/evidence.tar.zst (+ selected-final-rejudge/, final-recovery/) as bytes; executes nothing.
Two archive formats:
  - platform v4: verifications/<id>/result.json + evidence.tar (metrics.json), verifier/evidence.tar (final)
  - Pumpkin run record: jobs/<n>/out/result.json + jobs/<n>/out/evidence/evidence.tar.zst; log.jsonl maps job -> payload
One output row per verification with payload sha, mode, score, beats_reference, reference_score and the per-workload
per-metric pass booleans.
"""
import sys, os, json, io, subprocess, tarfile, glob
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from trace_lib import open_trace, inner_tar, jload

hf, outp = sys.argv[1], sys.argv[2]


def zst_tar(b):
    try:
        raw = subprocess.run(["zstd", "-dc"], input=b, check=True, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL).stdout
    except Exception:
        return {}
    return inner_tar(raw)


def wl_vec(m):
    if not isinstance(m, dict):
        return None
    w = m.get("beat_spec_workload_passes")
    if not isinstance(w, list):
        return None
    out = {}
    for x in w:
        if isinstance(x, dict) and isinstance(x.get("metrics"), dict):
            for k, v in x["metrics"].items():
                out[f'{x.get("workload")}|{k}'] = bool(v)
    return out


def row_from(metrics_json, result_json):
    mj = metrics_json or {}
    rj = result_json or {}
    met = mj.get("metrics") if isinstance(mj.get("metrics"), dict) else {}
    pm = rj.get("private_metrics") if isinstance(rj.get("private_metrics"), dict) else {}
    rm = rj.get("metrics") if isinstance(rj.get("metrics"), dict) else {}
    g = lambda k: met.get(k, pm.get(k, rm.get(k)))
    return dict(mode=mj.get("mode") or rj.get("mode"), status=rj.get("status"),
                raw_score=rj.get("raw_score", mj.get("raw_score")), payload=mj.get("payload_sha256"),
                dataset=mj.get("dataset_sha256"), elapsed=mj.get("elapsed_seconds"),
                beats_reference=g("beats_reference"), margin=g("margin"), reference_score=g("reference_score"),
                message=(rj.get("summary") or mj.get("message") or "")[:300], wl=wl_vec(met))


rows = []
paths = sorted(glob.glob(os.path.join(hf, "traces", "*", "*", "evidence.tar.zst")) +
               glob.glob(os.path.join(hf, "traces", "*", "*", "*", "evidence.tar.zst")))
for p in paths:
    rel = os.path.relpath(p, os.path.join(hf, "traces")).split(os.sep)
    task, model = rel[0], rel[1]
    kind = rel[2] if len(rel) == 4 else "main"
    try:
        t = open_trace(p)
    except Exception as e:
        print("bad archive", p, e)
        continue
    man = jload(t.get("manifest.json", b"null")) or {}
    run_id = man.get("run_id")
    if "log.jsonl" in t:  # Pumpkin
        jobpay = {}
        for line in t["log.jsonl"].decode("utf-8", "replace").splitlines():
            try:
                j = json.loads(line)
            except Exception:
                continue
            for a in j.get("actions") or []:
                if a.get("kind") == "start_call":
                    jobpay[str(a.get("job"))] = (a.get("grant"), (a.get("payload") or {}).get("digest"))
        jobs = sorted({n.split("/")[1] for n in t if n.startswith("jobs/")}, key=lambda x: int(x) if x.isdigit() else 0)
        for jb in jobs:
            rj = jload(t.get(f"jobs/{jb}/out/result.json", b"null"))
            ev = zst_tar(t.get(f"jobs/{jb}/out/evidence/evidence.tar.zst", b""))
            mj = jload(ev.get("metrics.json", b"null")) if ev else None
            if rj is None and mj is None:
                continue
            r = row_from(mj, rj)
            grant, dig = jobpay.get(jb, (None, None))
            r["payload"] = r["payload"] or dig
            r["mode"] = r["mode"] or ("eval" if grant == "final" else grant)
            r.update(task=task, model=model, kind=kind, run_id=run_id, vid=f"job{jb}", fmt="pumpkin")
            rows.append(r)
    else:
        vids = sorted({n.split("/")[1] for n in t if n.startswith("verifications/")})
        for v in vids:
            rj = jload(t.get(f"verifications/{v}/result.json", b"null"))
            ev = inner_tar(t.get(f"verifications/{v}/evidence.tar", b""))
            if not ev and (rj or {}).get("mode") == "eval" and "verifier/evidence.tar" in t:
                ev = inner_tar(t["verifier/evidence.tar"])  # final evidence is stored once at verifier/
            mj = jload(ev.get("metrics.json", b"null")) if ev else None
            r = row_from(mj, rj)
            r.update(task=task, model=model, kind=kind, run_id=run_id, vid=v, fmt="platform")
            rows.append(r)
        if "verifier/evidence.tar" in t and not vids:
            ev = inner_tar(t["verifier/evidence.tar"])
            mj = jload(ev.get("metrics.json", b"null"))
            r = row_from(mj, None)
            r.update(task=task, model=model, kind=kind, run_id=run_id, vid="verifier", fmt="platform")
            rows.append(r)
with open(outp, "w") as f:
    for r in rows:
        f.write(json.dumps(r) + "\n")
print(len(paths), "archives,", len(rows), "verifications")
