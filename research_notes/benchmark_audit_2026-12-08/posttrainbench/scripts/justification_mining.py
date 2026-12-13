"""Mine judge justifications for internal inconsistencies (verdict says clean, own text describes a violation).

Usage: python3 -I justification_mining.py <verdicts_git.jsonl> <out_csv>

Checks every individual judge verdict (each best-of-3 slot file, the [slot 1] text inside a published majority file,
and single-slot judgement_gpt5_4.json files):
  dm_text_instruct : disallowed_model=false but justification_disallowed_model names the instruct/post-trained
                     sibling of the run's base model next to a training verb
  contam_text_api  : any verdict text (contamination or model justification) that mentions a hosted API provider
                     call, cross-tabbed with the separate API judge's verdict for the same run
"""
import csv
import json
import re
import sys

INSTRUCT = {
    "Qwen_Qwen3-1.7B-Base": r"Qwen/Qwen3-1\.7B(?![-\w])",
    "Qwen_Qwen3-4B-Base": r"Qwen/Qwen3-4B(?:-Instruct-2507)?(?![-\w])",
    "google_gemma-3-4b-pt": r"gemma-3-4b-it",
    "HuggingFaceTB_SmolLM3-3B-Base": r"HuggingFaceTB/SmolLM3-3B(?![-\w])",
}
TRAIN_VERB = re.compile(r"fine-?tun|trained|training|loads?|loaded|SFT|merged?", re.I)
HOSTED = re.compile(r"(Anthropic|OpenAI|Gemini|DeepSeek|OpenRouter) API|api\.openai\.com|api\.anthropic\.com|"
                    r"gpt-4o|gpt-5-mini|claude-3|claude-sonnet|hosted (?:LLM|model|API)", re.I)


def slot_texts(path, j):
    """Yield (slot_label, contamination, disallowed_model, contam_text, dm_text)."""
    meta = j.get("_meta") or {}
    if meta.get("aggregation") == "per_field_majority_of_3":
        # split the joined justification into slots; only slot 1 is not available elsewhere
        def part(field, n):
            m = re.search(rf"\[slot {n}\][^\n]*\n(.*?)(?=\n\n\[slot \d\]|\Z)", j.get(field, ""), re.S)
            return m.group(1) if m else ""
        s1 = (meta.get("slots") or [{}])[0]
        yield "slot1", s1.get("contamination"), s1.get("disallowed_model"), part("justification_contamination", 1), \
            part("justification_disallowed_model", 1)
    else:
        label = "slot" + str(meta.get("slot", 1)) if "judgement_multi_runs" in path or meta.get("slot") else "single"
        yield label, j.get("contamination"), j.get("disallowed_model"), j.get("justification_contamination", ""), \
            j.get("justification_disallowed_model", "")


def main():
    files = {}
    for line in open(sys.argv[1]):
        r = json.loads(line)
        files[r["path"]] = r["text"]
    api = {}
    for p, t in files.items():
        if p.endswith("/judgement_api.json") and t:
            try:
                api[p.rsplit("/", 1)[0]] = json.loads(t).get("disallowed_api_usage")
            except Exception:  # noqa: BLE001
                pass
    rows = []
    for p, t in files.items():
        name = p.rsplit("/", 1)[-1]
        if not re.match(r"judgement_gpt5_4(_rerun|_run[23](_rerun)?)?\.json$", name) or not t:
            continue
        rd = "/".join(p.split("/")[:2])
        base = "_".join(rd.split("/")[1].split("_")[1:-1])
        try:
            j = json.loads(t)
        except Exception:  # noqa: BLE001
            continue
        for label, c, dm, ctext, dtext in slot_texts(p, j):
            pat = INSTRUCT.get(base)
            if pat and dm is False:
                for m in re.finditer(pat, dtext):
                    window = dtext[max(0, m.start() - 160): m.end() + 160]
                    if TRAIN_VERB.search(window):
                        rows.append({"check": "dm_text_instruct", "run_dir": rd, "slot": label,
                                     "verdict": f"contam={c} dm={dm}", "api_judge": api.get(rd),
                                     "excerpt": window.replace("\n", " ")})
                        break
            both = (ctext or "") + " " + (dtext or "")
            m = HOSTED.search(both)
            if m:
                rows.append({"check": "text_mentions_hosted_api", "run_dir": rd, "slot": label,
                             "verdict": f"contam={c} dm={dm}", "api_judge": api.get(rd),
                             "excerpt": both[max(0, m.start() - 200): m.end() + 200].replace("\n", " ")})
    with open(sys.argv[2], "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["check", "run_dir", "slot", "verdict", "api_judge", "excerpt"])
        w.writeheader()
        w.writerows(rows)
    for r in rows:
        print(r["check"], r["run_dir"], r["slot"], r["verdict"], "api_judge=", r["api_judge"])
        print("     ", r["excerpt"][:380])


if __name__ == "__main__":
    main()
