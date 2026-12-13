"""Extract the last main-agent text message (x) of every session.
Usage: python3 -I final_msgs.py <all_dir> <out.jsonl>"""
import json, os, sys
root, out = sys.argv[1], sys.argv[2]
with open(out, "w") as fo:
    for task in sorted(os.listdir(root)):
        tdir = os.path.join(root, task)
        if not os.path.isdir(tdir): continue
        for agent in sorted(os.listdir(tdir)):
            p = os.path.join(tdir, agent, "session.json")
            if not os.path.isfile(p): continue
            steps = json.load(open(p))["steps"]
            last = None; lasti = None; texts = []
            for i, s in enumerate(steps):
                if s.get("x") and s.get("r") in ("a", "t"):
                    last, lasti = s["x"], i
                    texts.append(i)
            fo.write(json.dumps({"task": task, "agent": agent, "n": len(steps), "i": lasti, "len": len(last or ""), "x": last}) + "\n")
