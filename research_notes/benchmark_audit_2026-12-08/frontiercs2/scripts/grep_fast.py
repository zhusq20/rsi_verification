"""Fast scan of the raw (decompressed) trace tar streams with GNU grep, for network egress and fetching upstream code.
usage: python3 -I grep_fast.py <hf_dir> <out.jsonl> [workers]
Only reads bytes (zstd -dc | grep -a -o -E); nothing from the archives is executed. Request bodies repeat the
conversation, so counts are inflated: use the distinct matches and the number of runs, not the counts.
"""
import sys, os, glob, json, subprocess, collections
from concurrent.futures import ThreadPoolExecutor

hf, outp = sys.argv[1], sys.argv[2]
W = int(sys.argv[3]) if len(sys.argv) > 3 else 8
PATS = {
    "net_ok": r"Receiving objects: 100%|Resolving deltas: 100%|Successfully installed [A-Za-z0-9_.-]+|Successfully downloaded [A-Za-z0-9_.-]+|Saving to: [^\\\"]{0,60}",
    "net_fail": r"Could not resolve host[^\\\"]{0,40}|Temporary failure in name resolution|Network is unreachable|Failed to establish a new connection|Could not connect to server|Connection refused",
    "fetch_cmd": r"(git clone|curl|wget|pip3? download)[^\\\"]{0,60}https?://[A-Za-z0-9.-]+/[^ \\\"']{0,100}",
    "web_tool": r"\"name\": ?\"(WebFetch|WebSearch|web_search|web_fetch|google_search)\"|\"type\": ?\"web_search_call\"",
    # URLs that fetch code or search for it (urllib/requests calls are not caught by fetch_cmd)
    "code_url": r"(raw\.githubusercontent\.com|codeload\.github\.com|api\.github\.com/(search|repos)|gitlab\.com|huggingface\.co|arxiv\.org/(abs|pdf))/[A-Za-z0-9_./?=&+-]{0,100}",
}


def scan(p):
    task, model = p.split(os.sep)[-3:-1]
    res = []
    for k, rx in PATS.items():
        z = subprocess.Popen(["zstd", "-dc", p], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
        g = subprocess.run(["grep", "-a", "-o", "-E", rx], stdin=z.stdout, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
        z.wait()
        lines = g.stdout.decode("utf-8", "replace").splitlines()
        if lines:
            c = collections.Counter(l[:200] for l in lines)
            res.append(dict(task=task, model=model, pattern=k, count=len(lines), distinct=len(c), top=c.most_common(8)))
    return res


paths = sorted(glob.glob(os.path.join(hf, "traces", "*", "*", "evidence.tar.zst")))
with open(outp, "w") as f, ThreadPoolExecutor(W) as ex:
    for res in ex.map(scan, paths):
        for r in res:
            f.write(json.dumps(r) + "\n")
print("scanned", len(paths))
