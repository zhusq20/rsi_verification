"""Build work_static/scores.json: slug -> {human_sota_name, human_sota, agents: {agent: [score, is_fallback]}}."""
import json, os, re, html, sys
root = sys.argv[1]
rows = json.load(open(os.path.join(root, "site/leaderboard_rows.json")))
hdr = [c[0] for c in rows[0]]
amap = {"Claude Fable 5.2": "claude-fable-5-2", "Claude Opus 5.5": "claude-opus-5-5", "GPT-6.2 Astra": "gpt-6-2-astra",
        "Gemini 4 Carbon": "gemini-4-carbon", "Muse Wonder Full": "muse-wonder-full", "Qwen4-Max": "qwen4-max",
        "Kimi K3.1 Pro": "kimi-k3-1-pro"}
title2slug = {}
for slug in os.listdir(os.path.join(root, "site/all")):
    p = os.path.join(root, "site/all", slug, "task.html")
    if os.path.exists(p):
        m = re.search(r"<h1[^>]*>(.*?)</h1>", open(p).read(), re.S)
        title2slug[re.sub("<[^>]+>", "", html.unescape(m.group(1))).strip()] = slug
out = {}
for row in rows[1:]:
    if len(row) < 3 or row[0][0] not in title2slug:
        continue
    slug = title2slug[row[0][0]]
    d = {"title": row[0][0], "human_sota_name": row[1][0], "human_sota": float(row[2][0]), "agents": {}}
    for i, c in enumerate(row[3:], start=3):
        d["agents"][amap[hdr[i]]] = [float(c[0]), bool(c[1])]
    out[slug] = d
print(len(out), "tasks with scores; missing:", sorted(set(title2slug.values()) - set(out)))
json.dump(out, open(os.path.join(root, "work_static/scores.json"), "w"), indent=1)
