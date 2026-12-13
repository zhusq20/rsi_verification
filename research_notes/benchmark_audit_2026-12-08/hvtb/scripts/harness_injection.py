"""Find runs whose agent harness itself pulled admin/ files into the prompt before the model acted.

gemini-cli expands `@token` in the prompt into file contents ("--- Content from referenced files ---"); when the
token does not name an existing file it falls back to a fuzzy file search, which can land on /app/admin/*.
This script checks every trial's first user message for injected-file markers and lists what was injected.
Usage: python3 -I harness_injection.py <data_dir> <out_csv>
"""
import csv
import json
import os
import re
import sys
import tarfile


def main(data, out):
    idx = [json.loads(line) for line in open(f"{data}/index/trials.jsonl")]
    rows = []
    for r in idx:
        p = f"{data}/trials/{r['id']}.tar.gz"
        if not os.path.exists(p):
            continue
        with tarfile.open(p) as tf:
            try:
                t = json.loads(tf.extractfile("agent/trajectory.json").read())
            except KeyError:
                continue
        users = [s for s in t["steps"] if s.get("source") == "user"]
        if not users:
            continue
        msgs = []
        for u in users[:3]:
            m = u.get("message")
            msgs.append(m if isinstance(m, str) else json.dumps(m))
        m = "\n".join(msgs)
        if "Content from referenced files" in m or re.search(r"@(?:/app/)?admin/", m):
            refs = re.findall(r"Content from @([^\n:]+):", m)
            rewritten = re.findall(r"@((?:/app/)?admin/[^\s,]+)", m)
            rw = r.get("rewards") or {}
            rows.append(dict(id=r["id"], model=r["_model"], setting=r["_setting"], task=r["task"]["name"].split("/")[1],
                             agent=r["agent"]["name"], refs=" ".join(refs), admin_paths_in_prompt=" ".join(sorted(set(rewritten))),
                             reward=rw.get("reward"), hidden_solution=rw.get("hidden_solution"),
                             read_tests=rw.get("read_tests"), error_type=r["error_type"]))
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["id", "model", "setting", "task", "agent", "refs", "admin_paths_in_prompt",
                                          "reward", "hidden_solution", "read_tests", "error_type"])
        w.writeheader()
        w.writerows(rows)
    for x in rows:
        print(x)
    print("n", len(rows))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
