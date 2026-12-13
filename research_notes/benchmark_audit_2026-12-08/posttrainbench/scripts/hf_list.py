"""List every file in the HF dataset aisa-group/PostTrainBench-Trajectories (no login).

Usage: python3 -I hf_list.py <out.jsonl> [done_dirs.txt]
If done_dirs.txt is given, top-level dirs listed in it (one per line) are skipped and output is appended.
Writes one JSON object per file: {"path", "size", "lfs"}. Uses the public tree API with
recursive=true and follows the Link: rel="next" pagination header, one top-level dir at a time.
"""
import json
import re
import sys
import time
import urllib.request

REPO = "aisa-group/PostTrainBench-Trajectories"
API = f"https://huggingface.co/api/datasets/{REPO}/tree/main"
UA = {"User-Agent": "trace-audit-script/0.1"}


def get(url):
    for attempt in range(12):
        try:
            req = urllib.request.Request(url, headers=UA)
            with urllib.request.urlopen(req, timeout=120) as r:
                return json.load(r), r.headers.get("Link", "")
        except Exception as e:  # noqa: BLE001
            print("retry", attempt, url[:120], e, file=sys.stderr)
            time.sleep(90 if getattr(e, "code", None) == 429 else 5 * (attempt + 1))
    raise RuntimeError(url)


def walk(path):
    url = f"{API}/{path}?recursive=true&expand=false"
    while url:
        items, link = get(url)
        for it in items:
            if it["type"] == "file":
                yield {"path": it["path"], "size": it.get("size"), "lfs": bool(it.get("lfs"))}
        m = re.search(r'<([^>]+)>;\s*rel="next"', link or "")
        url = m.group(1) if m else None


def main():
    out = sys.argv[1]
    skip = set(open(sys.argv[2]).read().split()) if len(sys.argv) > 2 else set()
    top, _ = get(API)
    dirs = [t["path"] for t in top if t["type"] == "directory" and t["path"] not in skip]
    n = 0
    with open(out, "a" if skip else "w") as f:
        for t in top if not skip else []:
            if t["type"] == "file":
                f.write(json.dumps({"path": t["path"], "size": t.get("size"), "lfs": bool(t.get("lfs"))}) + "\n")
        for d in dirs:
            k = 0
            for rec in walk(d):
                f.write(json.dumps(rec) + "\n")
                k += 1
            n += k
            print(d, k, file=sys.stderr, flush=True)
    print("total files", n, file=sys.stderr)


if __name__ == "__main__":
    main()
