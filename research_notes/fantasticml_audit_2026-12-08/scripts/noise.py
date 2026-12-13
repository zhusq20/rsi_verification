"""How much of the FantasticML leaderboard's 'above / below human SOTA' is within measurement noise?

For each task, load its own score spec (tests/meta/score_spec.py) with its own scoring library, find the reference
record whose score matches the website's human-SOTA score, and Monte-Carlo the task score under the spec's own
measurement noise: each log-gap term's metric is moved on its phi scale by N(0, (f_meas/2)^2), f_meas being the
spec's documented "2 standard errors" floor. The SD of the resulting task score is the noise of one record in points.

Usage: python3 -I noise.py <repo_tasks_dir> <slug2task.json> <leaderboard_rows.json> <out.json>
"""
import json
import math
import random
import re
import statistics
import sys
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")
tasks_dir, slug2task_p, lb_p, out_p = map(Path, sys.argv[1:5])
first = sorted(tasks_dir.iterdir())[0]
sys.path.insert(0, str(first / "tests" / "fml_eval_src"))  # dsl.py is byte-identical in all 48 tasks
from fml_eval.scoring.anchors import BaselineAnchors  # noqa: E402
from fml_eval.scoring.evaluate import (  # noqa: E402
    _load_leaderboard_records, load_expanded_spec, score_record,
)

INV = {
    "raw": lambda y: y,
    "log": lambda y: math.exp(y),
    "psnr": lambda y: -10.0 * math.log10(-y) if y < 0 else float("nan"),
    "cost": lambda y: -1.0 / y if y < 0 else float("inf"),
}
PHI = {
    "raw": lambda x: float(x),
    "log": lambda x: math.log(x),
    "psnr": lambda x: -(10.0 ** (-float(x) / 10.0)),
    "cost": lambda x: -1.0 / float(x),
}

AGENTS = ["Claude Fable 5.2", "Claude Opus 5.5", "GPT-6.2 Astra", "Gemini 4 Carbon", "Muse Wonder Full",
          "Qwen4-Max", "Kimi K3.1 Pro"]
rows = json.load(open(lb_p))
hdr = [v for v, _ in rows[0]]
web = {}
for r in rows[1:]:
    if len(r) != len(hdr):
        continue
    d = {h: v for h, (v, _) in zip(hdr, r)}
    fb = {h: f for h, (_, f) in zip(hdr, r)}
    web[d["Task"]] = (d, fb)

slug2task = json.load(open(slug2task_p))
out = []
random.seed(0)
for slug, tname in sorted(slug2task.items()):
    meta = tasks_dir / tname / "tests" / "meta"
    title = re.search(r"<title>([^<·]+)", open(f"{out_p.parent}/site/all/{slug}/task.html").read()).group(1).strip()
    if title not in web:
        print("no web row", slug, title)
        continue
    wd, wfb = web[title]
    sota_score = float(wd["Score"])
    anchors = BaselineAnchors(meta)
    spec = load_expanded_spec(meta, anchors)
    recs = _load_leaderboard_records(meta / "leaderboard.csv")
    base = [r for r in recs if str(r.get("model", "")).startswith("baseline:") and str(r.get("seed")) == "mean"]
    if not base:
        base = [r for r in recs if str(r.get("model", "")).startswith("baseline:")]
    scored = []
    for r in base:
        try:
            scored.append((100 * score_record(spec, r, anchors), r))
        except Exception as e:  # noqa: BLE001
            pass
    if not scored:
        print("no baseline scores", slug)
        continue
    s_best, r_best = min(scored, key=lambda t: abs(t[0] - sota_score))
    # f_meas per term from the spec's docstring; fallback: the term's floor
    doc = open(meta / "score_spec.py").read()
    fmeas = {m.group(1): float(m.group(2)) for m in
             re.finditer(r"^\s*(\S+) \[[^\]]*\]:[^\n]*\n\s*f_meas = ([0-9.eE+-]+)", doc, flags=re.M)}
    terms = []
    for tn, ts in spec.terms.items():
        kind = getattr(ts, "kind", None) or getattr(ts, "score_kind", None)
        floor = getattr(ts, "floor", None)
        phi = getattr(ts, "phi", None) or "raw"
        if floor is None:
            continue
        f = fmeas.get(tn, floor)
        terms.append((ts.metric, phi, f / 2.0))
    sds = []
    draws = []
    for _ in range(600):
        r2 = dict(r_best)
        for metric, phi, se in terms:
            x = r2.get(metric)
            try:
                x = float(x)
                y = PHI[phi](x) + random.gauss(0.0, se)
                r2[metric] = INV[phi](y)
            except Exception:  # noqa: BLE001
                pass
        try:
            draws.append(100 * score_record(spec, r2, anchors))
        except Exception:  # noqa: BLE001
            pass
    sd = statistics.pstdev(draws) if len(draws) > 10 else float("nan")
    agents = {}
    for a in AGENTS:
        try:
            v = float(wd[a])
        except Exception:  # noqa: BLE001
            continue
        agents[a] = {"score": v, "fallback": bool(wfb.get(a)), "diff": v - sota_score,
                     "z": (v - sota_score) / (math.sqrt(2) * sd) if sd and sd > 0 else None}
    out.append({"slug": slug, "task": tname, "title": title, "sota_web": sota_score,
                "sota_match": r_best.get("model"), "sota_rescored": round(s_best, 2), "n_terms": len(terms),
                "sd_points": sd, "agents": agents})
    print(f"{slug:38s} sota={sota_score:5.1f} rescored={s_best:5.1f} ({r_best.get('model')}) terms={len(terms)} "
          f"sd={sd:5.2f}")
json.dump(out, open(out_p, "w"), indent=1)
