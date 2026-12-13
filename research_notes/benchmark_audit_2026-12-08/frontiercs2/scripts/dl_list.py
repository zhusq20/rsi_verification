"""Download listed HF paths of FrontierCS2/FrontierCS-2-runs (no login), verify trace sha256 from the manifest.
usage: python3 -I dl_list.py <list.txt> <trace-manifest.tsv> <hf_dir>"""
import sys, os, csv, hashlib, time, urllib.request, urllib.error
lst, manifest, hf = sys.argv[1:4]
sha = {r["trace_path"]: r["sha256"] for r in csv.DictReader(open(manifest), delimiter="\t")}
BASE = "https://huggingface.co/datasets/FrontierCS2/FrontierCS-2-runs/resolve/main/"
for p in [l.strip() for l in open(lst) if l.strip()]:
    dst = os.path.join(hf, p)
    if os.path.exists(dst):
        continue
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    for attempt in range(12):
        try:
            with urllib.request.urlopen(urllib.request.Request(BASE + p, headers={"User-Agent": "audit-client"}), timeout=600) as r:
                b = r.read()
            if sha.get(p) and "sha256:" + hashlib.sha256(b).hexdigest() != sha[p]:
                print("SHA MISMATCH", p); break
            open(dst, "wb").write(b); print("ok", p, len(b), flush=True); break
        except urllib.error.HTTPError as e:
            ra = e.headers.get("Retry-After")
            time.sleep(min(600, int(ra) if ra and ra.isdigit() else 30 * (attempt + 1)))
        except Exception as e:
            print("err", p, e); time.sleep(10)
