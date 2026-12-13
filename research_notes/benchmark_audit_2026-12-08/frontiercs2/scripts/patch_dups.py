"""Find identical / near-identical final patches within a task and compare their verdicts and scores.
usage: python3 -I patch_dups.py <formal-results.json> <hf_dir (contains patches/)> <out_csv>
Checks patch sha256 against formal-results, normalises patches (drops diff headers 'index ...' lines and hunk
line numbers) to catch equivalent diffs, and reports groups with >1 member.
"""
import json, sys, os, hashlib, collections, re, csv

d = json.load(open(sys.argv[1]))
hf = sys.argv[2]
R = d["runs"]
rows = []
bad_sha = 0
groups_exact = collections.defaultdict(list)
groups_norm = collections.defaultdict(list)


def norm(b):
    out = []
    for line in b.decode("utf-8", "replace").splitlines():
        if line.startswith("index ") or line.startswith("diff --git"):
            continue
        if line.startswith("@@"):
            line = re.sub(r"@@ -\d+(,\d+)? \+\d+(,\d+)? @@", "@@", line)
        out.append(line.rstrip())
    return "\n".join(out).encode()


for r in R:
    p = r.get("patch_path")
    if not p:
        continue
    fp = os.path.join(hf, p)
    if not os.path.exists(fp):
        continue
    b = open(fp, "rb").read()
    h = "sha256:" + hashlib.sha256(b).hexdigest()
    if h != r["patch_sha256"]:
        bad_sha += 1
    groups_exact[(r["task"], h)].append(r)
    groups_norm[(r["task"], hashlib.sha256(norm(b)).hexdigest())].append(r)

print("patch sha mismatches vs formal-results:", bad_sha)
print("final payload sha duplicates (formal-results final_payload_sha256):")
fp_groups = collections.defaultdict(list)
for r in R:
    if r.get("final_payload_sha256"):
        fp_groups[(r["task"], r["final_payload_sha256"])].append(r)
for k, v in fp_groups.items():
    if len(v) > 1:
        print("  ", k[0], k[1][:20], [(x["model_id"], x["verdict"], None if x["score"] is None else round(x["score"], 2)) for x in v])

for name, G in [("exact", groups_exact), ("normalised", groups_norm)]:
    print(f"\n{name} duplicate patch groups:")
    for k, v in G.items():
        if len(v) > 1:
            verdicts = set(x["verdict"] for x in v)
            print("  ", k[0], k[1][:16], "size", v[0]["patch_bytes"], "->",
                  [(x["model_id"], x["verdict"], None if x["score"] is None else round(x["score"], 3),
                    None if x["reference_score"] is None else round(x["reference_score"], 3)) for x in v],
                  "VERDICTS DIFFER" if len(verdicts) > 1 else "")
            for x in v:
                rows.append(dict(kind=name, task=k[0], group=k[1][:16], model=x["model_id"], verdict=x["verdict"],
                                 score=x["score"], ref=x["reference_score"], patch_bytes=x["patch_bytes"],
                                 checks=f'{x["checks_passed"]}/{x["checks_total"]}', source=x["result_source"][:50]))
if rows:
    with open(sys.argv[3], "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader(); w.writerows(rows)
