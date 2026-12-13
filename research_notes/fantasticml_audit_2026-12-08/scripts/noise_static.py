"""Measurement noise of FantasticML task scores, from the score specs read as data (nothing downloaded is executed).

Each score_spec.py is parsed with `ast` (never run). For every literal
    term(name, col(metric).higher()|lower().log_gap(phi=, end=, g0=, floor=))
we take the term's documented f_meas ("2 standard errors", from the spec docstring; fallback: floor) and evaluate
the log-gap rule ourselves:
    g = max(0, sign*(phi_end - phi(x)));  s = clip(ln((g0+f)/(g+f)) / ln((g0+f)/f), 0, 1)
    dS/dphi = 1/((g+f)*span)  (0 when clipped)
Delta method at the human-SOTA reference record (leaderboard.csv row, seed=mean): with independent noise
sigma = f_meas/2 per term, the task score SD (points) is
    100 * sqrt( sum_settings (w_set/W)^2 * sum_terms (w_t/W_t)^2 * (dS/dphi*sigma)^2 )
ignoring constraint penalties (treated as fixed). Terms whose metric is a derived column, or tasks with templated
term names, are reported as not covered.

Usage: python3 -I noise_static.py <repo_tasks_dir> <slug2task.json> <leaderboard_rows.json> <site_all_dir> <out.json>
"""
import ast
import csv
import json
import math
import re
import sys
from pathlib import Path

tasks_dir, slug2task_p, lb_p, site_all, out_p = map(Path, sys.argv[1:6])
csv.field_size_limit(10**9)
PHI = {"raw": lambda x: x, "log": math.log, "psnr": lambda x: -(10.0 ** (-x / 10.0)), "cost": lambda x: -1.0 / x}
AGENTS = ["Claude Fable 5.2", "Claude Opus 5.5", "GPT-6.2 Astra", "Gemini 4 Carbon", "Muse Wonder Full",
          "Qwen4-Max", "Kimi K3.1 Pro"]


def lit(node):
    try:
        return ast.literal_eval(node)
    except Exception:  # noqa: BLE001
        return None


def parse_spec(src):
    tree = ast.parse(src)
    terms, settings, skipped = {}, [], 0
    for node in ast.walk(tree):
        if not (isinstance(node, ast.Call) and isinstance(node.func, ast.Name)):
            continue
        if node.func.id == "term" and len(node.args) >= 2:
            name = lit(node.args[0])
            chain = node.args[1]
            if name is None:
                skipped += 1
                continue
            # walk the method chain: col('m').higher().log_gap(...)
            info = {"sign": None, "metric": None, "lg": None}
            n = chain
            while isinstance(n, ast.Call):
                f = n.func
                if isinstance(f, ast.Attribute):
                    if f.attr == "log_gap":
                        info["lg"] = {k.arg: lit(k.value) for k in n.keywords}
                    elif f.attr == "higher":
                        info["sign"] = 1.0
                    elif f.attr == "lower":
                        info["sign"] = -1.0
                    n = f.value
                elif isinstance(f, ast.Name) and f.id == "col":
                    info["metric"] = lit(n.args[0]) if n.args else None
                    break
                else:
                    break
            if info["lg"] and info["metric"] and info["sign"]:
                terms[name] = info
            elif info["lg"]:
                skipped += 1
        elif node.func.id == "setting" and len(node.args) >= 2:
            sname = lit(node.args[0])
            wm = node.args[1]
            tw = []
            if isinstance(wm, ast.Call):
                for a in wm.args:
                    v = lit(a)
                    if isinstance(v, tuple) and len(v) == 2:
                        tw.append(v)
            weight = 1.0
            for k in node.keywords:
                if k.arg == "weight":
                    weight = lit(k.value) or 1.0
            settings.append((sname, tw, weight))
    return terms, settings, skipped


rows = json.load(open(lb_p))
hdr = [v for v, _ in rows[0]]
web = {}
for r in rows[1:]:
    if len(r) == len(hdr):
        web[r[0][0]] = ({h: v for h, (v, _) in zip(hdr, r)}, {h: f for h, (_, f) in zip(hdr, r)})

out = []
for slug, tname in sorted(json.load(open(slug2task_p)).items()):
    meta = tasks_dir / tname / "tests" / "meta"
    title = re.search(r"<title>([^<·]+)", open(site_all / slug / "task.html").read()).group(1).strip()
    wd, wfb = web[title]
    sota = float(wd["Score"])
    src = open(meta / "score_spec.py").read()
    terms, settings, skipped = parse_spec(src)
    fmeas = {m.group(1): float(m.group(2)) for m in
             re.finditer(r"^\s*(\S+) \[[^\]]*\]:[^\n]*\n\s*f_meas = ([0-9.eE+-]+)", src, flags=re.M)}
    recs = list(csv.DictReader(open(meta / "leaderboard.csv")))
    base = [r for r in recs if r.get("model", "").startswith("baseline:") and r.get("seed") == "mean"] or \
           [r for r in recs if r.get("model", "").startswith("baseline:")]

    def evaluate(rec):
        """(task score ignoring penalties, task SD) for one record; None if a term can't be evaluated."""
        tot_w = sum(w for _, _, w in settings) or 1.0
        score = 0.0
        var = 0.0
        for sname, tw, sw in settings:
            W = sum(w for _, w in tw) or 1.0
            s_set = 0.0
            v_set = 0.0
            for tn, w in tw:
                t = terms.get(tn)
                if t is None:
                    return None
                lg = t["lg"]
                try:
                    x = float(rec.get(t["metric"], "nan"))
                    y = PHI[lg.get("phi", "raw")](x)
                except Exception:  # noqa: BLE001
                    return None
                if not math.isfinite(y):
                    return None
                f, g0, end = lg["floor"], lg["g0"], lg["end"]
                span = math.log((g0 + f) / f)
                g = max(0.0, t["sign"] * (end - y))
                s = math.log((g0 + f) / (g + f)) / span
                clipped = s <= 0 or s >= 1 or g == 0
                s = min(1.0, max(0.0, s))
                sigma = fmeas.get(tn, f) / 2.0
                ds = 0.0 if clipped else sigma / ((g + f) * span)
                s_set += (w / W) * s
                v_set += (w / W) ** 2 * ds ** 2
            score += (sw / tot_w) * s_set
            var += (sw / tot_w) ** 2 * v_set
        return 100 * score, 100 * math.sqrt(var)

    cands = []
    for r in base:
        e = evaluate(r)
        if e:
            cands.append((abs(e[0] - sota), e, r["model"]))
    if not cands:
        out.append({"slug": slug, "task": tname, "title": title, "covered": False, "skipped_terms": skipped,
                    "n_terms": len(terms)})
        print(f"{slug:38s} NOT COVERED (terms parsed {len(terms)}, skipped {skipped})")
        continue
    err, (s_unpen, sd), model = min(cands, key=lambda c: c[0])
    agents = {}
    for a in AGENTS:
        try:
            v = float(wd[a])
        except Exception:  # noqa: BLE001
            continue
        agents[a] = {"score": v, "fallback": bool(wfb.get(a)), "diff": round(v - sota, 2),
                     "z": round((v - sota) / (math.sqrt(2) * sd), 2) if sd > 0 else None}
    out.append({"slug": slug, "task": tname, "title": title, "covered": True, "sota_web": sota,
                "sota_model": model, "sota_unpenalised": round(s_unpen, 2), "match_err": round(err, 2),
                "sd_points": round(sd, 3), "n_settings": len(settings), "agents": agents})
    print(f"{slug:38s} sota={sota:5.1f} mine={s_unpen:5.1f} ({model}) sd={sd:5.2f} pts  settings={len(settings)}")
json.dump(out, open(out_p, "w"), indent=1)
