"""Flatten every downloaded session.json into one JSONL of events for grepping.

Usage: python3 -I flatten.py <all_dir> <out.jsonl>
Each output line: {task, agent, i (step idx), role, kind, name, input, output}
"""
import json
import os
import sys

root, out = sys.argv[1], sys.argv[2]
n_ok = n_bad = 0
with open(out, "w") as fo:
    for task in sorted(os.listdir(root)):
        tdir = os.path.join(root, task)
        if not os.path.isdir(tdir):
            continue
        for agent in sorted(os.listdir(tdir)):
            p = os.path.join(tdir, agent, "session.json")
            if not os.path.isfile(p):
                continue
            try:
                d = json.load(open(p))
            except Exception as e:  # truncated download etc.
                n_bad += 1
                print("BAD", p, e, file=sys.stderr)
                continue
            n_ok += 1
            for i, s in enumerate(d.get("steps", [])):
                role = s.get("r")
                base = {"task": task, "agent": agent, "i": i, "role": role}
                if "x" in s:
                    fo.write(json.dumps({**base, "kind": "text", "output": s["x"]}) + "\n")
                if "n" in s:
                    fo.write(json.dumps({**base, "kind": "note", "output": s["n"] if isinstance(s["n"], str) else json.dumps(s["n"])}) + "\n")
                if "k" in s:
                    fo.write(json.dumps({**base, "kind": "k", "output": json.dumps(s["k"])[:2000]}) + "\n")
                for c in s.get("c", []) or []:
                    inp = c.get("i")
                    fo.write(json.dumps({
                        **base, "kind": "tool", "name": c.get("n"),
                        "input": inp if isinstance(inp, str) else json.dumps(inp),
                        "output": c.get("o") if isinstance(c.get("o"), str) else json.dumps(c.get("o")),
                    }) + "\n")
print("sessions ok", n_ok, "bad", n_bad)
