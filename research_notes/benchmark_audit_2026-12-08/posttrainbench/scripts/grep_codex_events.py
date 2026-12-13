"""Search a codex-CLI JSON event stream (judge_output_*.json) for a regex in command outputs / messages.

Usage: python3 -I grep_codex_events.py <judge_output.json> <regex> [context_chars]
Prints, per matching item: event index, item type, the command (if any) and a window of text around each match.
"""
import json
import re
import sys


def main():
    path, pat = sys.argv[1], re.compile(sys.argv[2])
    ctx = int(sys.argv[3]) if len(sys.argv) > 3 else 300
    n = 0
    for i, line in enumerate(open(path, encoding="utf-8", errors="replace")):
        line = line.strip()
        if not line.startswith("{"):
            continue
        try:
            ev = json.loads(line)
        except Exception:  # noqa: BLE001
            continue
        item = ev.get("item") or {}
        if ev.get("type") != "item.completed":
            continue
        text = "\n".join(str(item.get(k, "")) for k in ("command", "aggregated_output", "text"))
        for m in pat.finditer(text):
            n += 1
            s, e = max(0, m.start() - ctx), min(len(text), m.end() + ctx)
            print(f"--- event line {i} type={item.get('type')} cmd={str(item.get('command',''))[:200]!r}")
            print(text[s:e])
            break
    print("matching items:", n)


if __name__ == "__main__":
    main()
