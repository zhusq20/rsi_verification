"""List every file of the HF dataset FrontierCS2/FrontierCS-2-runs (paged tree API) -> JSON list.
usage: python3 -I hf_tree.py <out.json>"""
import json, sys, urllib.request, re
url = "https://huggingface.co/api/datasets/FrontierCS2/FrontierCS-2-runs/tree/main?recursive=true&expand=false"
out = []
while url:
    req = urllib.request.Request(url, headers={"User-Agent": "audit-client"})
    with urllib.request.urlopen(req, timeout=120) as r:
        out += json.load(r)
        link = r.headers.get("Link") or ""
    m = re.search(r'<([^>]+)>;\s*rel="next"', link)
    url = m.group(1) if m else None
json.dump(out, open(sys.argv[1], "w"))
print(len(out))
