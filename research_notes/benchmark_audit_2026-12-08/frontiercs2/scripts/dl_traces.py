"""Download a subset of FrontierCS 2 trace archives from Hugging Face (no login), verify sha256 against
metadata/trace-manifest.tsv, skip files already present.
usage: python3 -I dl_traces.py <hf_tree.json> <trace-manifest.tsv> <formal-results.json> <hf_dir> <max_bytes_each> [workers]
Selection: every auxiliary trace (selected-final-rejudge, final-recovery); the main trace of every record that has an
auxiliary trace; every main trace <= max_bytes_each.
"""
import json, sys, os, csv, hashlib, time, urllib.request, urllib.error, concurrent.futures as cf

tree, manifest, fr, hf, maxb = sys.argv[1:6]
workers = int(sys.argv[6]) if len(sys.argv) > 6 else 6
maxb = int(float(maxb))
sha = {r["trace_path"]: r["sha256"] for r in csv.DictReader(open(manifest), delimiter="\t")}
files = [x for x in json.load(open(tree)) if x["type"] == "file" and x["path"].startswith("traces/")]
aux = [x for x in files if x["path"].count("/") > 3]
aux_rec = {"/".join(x["path"].split("/")[1:3]) for x in aux}
sel = {}
for x in files:
    rec = "/".join(x["path"].split("/")[1:3])
    if x in aux or x["size"] <= maxb or (x["path"].count("/") == 3 and rec in aux_rec):
        sel[x["path"]] = x["size"]
print(len(sel), "files", round(sum(sel.values()) / 1e6), "MB")
BASE = "https://huggingface.co/datasets/FrontierCS2/FrontierCS-2-runs/resolve/main/"


def get(p):
    dst = os.path.join(hf, p)
    want = sha.get(p)
    if os.path.exists(dst) and os.path.getsize(dst) == sel[p]:
        return p, "skip"
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    req = urllib.request.Request(BASE + p, headers={"User-Agent": "audit-client"})
    err = ""
    for attempt in range(12):
        try:
            with urllib.request.urlopen(req, timeout=300) as r:
                b = r.read()
            h = "sha256:" + hashlib.sha256(b).hexdigest()
            if want and h != want:
                return p, "SHA MISMATCH"
            open(dst, "wb").write(b)
            return p, "ok"
        except urllib.error.HTTPError as e:
            err = repr(e)
            if e.code == 429:
                ra = e.headers.get("Retry-After")
                time.sleep(min(600, int(ra) if ra and ra.isdigit() else 60 * (attempt + 1)))
                continue
            time.sleep(5)
        except Exception as e:
            err = repr(e)
            time.sleep(5)
    return p, "FAIL " + err


res = {}
with cf.ThreadPoolExecutor(workers) as ex:
    for p, s in ex.map(get, sorted(sel)):
        res[s.split()[0]] = res.get(s.split()[0], 0) + 1
        if not s.startswith(("ok", "skip")):
            print(p, s)
print(res)
