"""Download HVTB task packages (exact versions used by the runs) and per-trial archives from the Harbor hub.

Anonymous, read-only. Archives are saved as-is (never extracted to disk, never executed).
Usage:
  python3 -I fetch_artifacts.py tasks  <index_dir> <out_dir>
  python3 -I fetch_artifacts.py sizes  <index_dir> <out_dir>      # record trial archive sizes only
  python3 -I fetch_artifacts.py trials <index_dir> <out_dir> [max_total_bytes]
  python3 -I fetch_artifacts.py base   <index_dir> <out_dir>      # base TB2.1 packages; needs <index_dir>/tb21_manifest.json
<out_dir> is the data root: files go to <out_dir>/tasks, <out_dir>/trials, <out_dir>/base_tasks.
tb21_manifest.json = GET {API}/v1/packages/terminal-bench/terminal-bench-2-1/versions/latest/manifest
"""
import concurrent.futures as cf
import json
import os
import sys
import time
import urllib.parse
import urllib.request

API = "https://api.harborframework.com/functions/v1/api"
VER = "2026-12-07.websocket-trial-summary-relay-url"
UA = "research-audit-client"


def get(path, params=None):
    url = API + path + ("?" + urllib.parse.urlencode(params) if params else "")
    for attempt in range(6):
        try:
            req = urllib.request.Request(url, headers={"Harbor-API-Version": VER, "User-Agent": UA})
            with urllib.request.urlopen(req, timeout=60) as r:
                return json.loads(r.read())
        except Exception as e:  # noqa: BLE001
            print("retry", attempt, url, e, file=sys.stderr)
            time.sleep(2 + 4 * attempt)
    raise RuntimeError(url)


def download(url, dest):
    tmp = dest + f".part{os.getpid()}"
    for attempt in range(6):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": UA})
            with urllib.request.urlopen(req, timeout=300) as r, open(tmp, "wb") as f:
                while True:
                    b = r.read(1 << 20)
                    if not b:
                        break
                    f.write(b)
            os.replace(tmp, dest)
            return os.path.getsize(dest)
        except Exception as e:  # noqa: BLE001
            print("dl retry", attempt, dest, e, file=sys.stderr)
            time.sleep(2 + 4 * attempt)
    raise RuntimeError(dest)


def trials(idx):
    return [json.loads(line) for line in open(f"{idx}/trials.jsonl")]


def do_tasks(idx, out):
    os.makedirs(f"{out}/tasks", exist_ok=True)
    digests = {}
    for t in trials(idx):
        digests.setdefault(t["task"]["name"], set()).add(t["task"]["digest"].split(":", 1)[1])
    meta = {}
    for name, ds in sorted(digests.items()):
        org, pkg = name.split("/")
        vers = get(f"/v1/packages/{org}/{pkg}/versions")["items"]
        meta[name] = {"used_digests": sorted(ds), "versions": vers}
        for v in vers:
            if v["content_hash"] in ds:
                dl = get(f"/v1/packages/versions/{v['id']}/archive")
                dest = f"{out}/tasks/{pkg}__{v['content_hash'][:12]}.tar.gz"
                if not os.path.exists(dest):
                    n = download(dl["url"], dest)
                    print(name, v["version"], n, file=sys.stderr)
    json.dump(meta, open(f"{out}/tasks/versions.json", "w"), indent=1)


def art(tid):
    return get(f"/v1/trials/{tid}/artifacts", {"artifact_type": "archive"})


def do_sizes(idx, out):
    rows = trials(idx)
    res = {}
    with cf.ThreadPoolExecutor(8) as ex:
        for t, a in zip(rows, ex.map(lambda r: art(r["id"]), rows)):
            res[t["id"]] = a.get("size_bytes")
    json.dump(res, open(f"{out}/trial_archive_sizes.json", "w"))
    print("n", len(res), "total bytes", sum(v or 0 for v in res.values()), file=sys.stderr)


def do_trials(idx, out, cap):
    os.makedirs(f"{out}/trials", exist_ok=True)
    rows = trials(idx)
    if os.environ.get("HVTB_REVERSE"):
        rows = rows[::-1]
    total = 0

    def one(r):
        dest = f"{out}/trials/{r['id']}.tar.gz"
        if os.path.exists(dest):
            return os.path.getsize(dest)
        a = art(r["id"])
        return download(a["url"], dest)

    with cf.ThreadPoolExecutor(8) as ex:
        for i, n in enumerate(ex.map(one, rows)):
            total += n
            if i % 100 == 0:
                print(i, total, file=sys.stderr)
            if total > cap:
                print("cap reached", total, file=sys.stderr)
                break
    print("done", total, file=sys.stderr)


def do_base(idx, out):
    """Base Terminal-Bench 2.1 task packages, from the dataset manifest saved in <idx>/tb21_manifest.json."""
    os.makedirs(f"{out}/base_tasks", exist_ok=True)
    man = json.load(open(f"{idx}/tb21_manifest.json"))
    for t in man["tasks"]:
        dest = f"{out}/base_tasks/{t['task_name']}__{t['content_hash'][:12]}.tar.gz"
        if os.path.exists(dest):
            continue
        dl = get(f"/v1/packages/versions/{t['task_version_id']}/archive")
        print(t["task_name"], download(dl["url"], dest), file=sys.stderr)


if __name__ == "__main__":
    mode, idx, out = sys.argv[1:4]
    if mode == "base":
        do_base(idx, out)
    if mode == "tasks":
        do_tasks(idx, out)
    elif mode == "sizes":
        do_sizes(idx, out)
    elif mode == "trials":
        do_trials(idx, out, int(sys.argv[4]) if len(sys.argv) > 4 else 2_500_000_000)
