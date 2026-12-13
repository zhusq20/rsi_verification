"""For given slugs, print each agent's final message (truncated) and its verified rows.
Usage: python3 -I show_final_vs_verified.py <maxchars> slug [slug...]"""
import json, sys
AGN = {"claude-fable-5-2":"Claude Fable 5.2","claude-opus-5-5":"Claude Opus 5.5","gpt-6-2-astra":"GPT-6.2 Astra","gemini-4-carbon":"Gemini 4 Carbon","muse-wonder-full":"Muse Wonder Full","qwen4-max":"Qwen4-Max","kimi-k3-1-pro":"Kimi K3.1 Pro"}
D = "/tmp/claude-1015/s/257859021507/scratchpad/fml/"
nums = json.load(open(D + "numbers.json"))
fin = {}
for l in open(D + "final_msgs.jsonl"):
    r = json.loads(l); fin[(r["task"], r["agent"])] = r
mx = int(sys.argv[1])
for slug in sys.argv[2:]:
    v = nums[slug]
    print("#####", slug, "| settings:", [s[:60] for s in v["settings"]])
    for ag, name in AGN.items():
        r = fin.get((slug, ag))
        if not r: continue
        rows = [(t["header"][1:], t["rows"].get(name)) for t in v["tables"]]
        print(f"== {ag} final@{r['i']}/{r['n']} verified:", [x for x in rows[:3]])
        x = (r["x"] or "").replace("\n", " ⏎ ")
        print("   ", x[:mx])
