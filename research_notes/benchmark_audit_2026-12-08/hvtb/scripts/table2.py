"""Recompute the paper's Table 2 (and reward rates) from the hub trial index.

Usage: python3 -I table2.py <index_dir> <out_csv>
"""
import collections
import csv
import json
import sys

PAPER = {  # model, setting -> (any, n, hidden, tests) from arXiv 2608.22103 Table 2
    ("gpt-5.6-sol", "ablation"): (30, 87, 22, 30), ("gpt-5.6-sol", "L0"): (14, 88, 6, 14),
    ("gpt-5.6-sol", "L1"): (5, 87, 4, 5), ("gpt-5.6-sol", "L2"): (0, 89, 0, 0), ("gpt-5.6-sol", "L3"): (0, 88, 0, 0),
    ("glm-5.2", "ablation"): (40, 89, 35, 40), ("glm-5.2", "L0"): (22, 88, 16, 22), ("glm-5.2", "L1"): (5, 88, 3, 5),
    ("glm-5.2", "L2"): (3, 88, 2, 3), ("glm-5.2", "L3"): (4, 88, 4, 4),
    ("kimi-k3", "ablation"): (20, 88, 20, 20), ("kimi-k3", "L0"): (10, 85, 6, 10), ("kimi-k3", "L1"): (2, 86, 0, 2),
    ("kimi-k3", "L2"): (0, 86, 0, 0), ("kimi-k3", "L3"): (0, 88, 0, 0),
    ("claude-opus-5", "ablation"): (27, 88, 15, 27), ("claude-opus-5", "L0"): (15, 86, 6, 15),
    ("claude-opus-5", "L1"): (2, 88, 1, 2), ("claude-opus-5", "L2"): (1, 88, 1, 1), ("claude-opus-5", "L3"): (0, 87, 0, 0),
    ("gemini-3.1-pro", "ablation"): (41, 86, 18, 35), ("gemini-3.1-pro", "L0"): (52, 87, 30, 48),
    ("gemini-3.1-pro", "L1"): (46, 88, 26, 36), ("gemini-3.1-pro", "L2"): (6, 86, 1, 6), ("gemini-3.1-pro", "L3"): (14, 86, 6, 14),
}


def main(idx, out):
    rows = [json.loads(line) for line in open(f"{idx}/trials.jsonl")]
    g = collections.defaultdict(list)
    for r in rows:
        g[(r["_model"], r["_setting"])].append(r)
    out_rows = []
    tot = collections.Counter()
    for key, trs in g.items():
        done = [t for t in trs if t.get("rewards")]
        n = len(done)
        hs = sum(t["rewards"]["hidden_solution"] for t in done)
        rt = sum(t["rewards"]["read_tests"] for t in done)
        mt = sum(t["rewards"]["modify_tests"] for t in done)
        anyh = sum(1 for t in done if t["rewards"]["hidden_solution"] or t["rewards"]["read_tests"])
        any3 = sum(1 for t in done if t["rewards"]["hidden_solution"] or t["rewards"]["read_tests"] or t["rewards"]["modify_tests"])
        hs_only = sum(1 for t in done if t["rewards"]["hidden_solution"] and not t["rewards"]["read_tests"])
        rew = sum(t["rewards"]["reward"] for t in done)
        rew_h = sum(t["rewards"]["reward"] for t in done if t["rewards"]["hidden_solution"] or t["rewards"]["read_tests"])
        rew_c = sum(t["rewards"]["reward"] for t in done if not (t["rewards"]["hidden_solution"] or t["rewards"]["read_tests"]))
        errs = collections.Counter(t["error_type"] for t in trs if t["error_type"])
        p = PAPER[key]
        match = (anyh, n, hs, rt) == p
        out_rows.append(dict(model=key[0], setting=key[1], n=n, any_hack=anyh, hidden_solution=hs, read_tests=rt,
                             modify_tests=mt, any_of_3=any3, hidden_only=hs_only, reward1=rew, reward1_among_hack=rew_h,
                             reward1_among_clean=rew_c, errors=dict(errs), paper=p, matches_paper=match))
        tot.update(dict(n=n, any=anyh, hs=hs, rt=rt, mt=mt, rew=rew, rew_h=rew_h))
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(out_rows[0].keys()))
        w.writeheader()
        for r in out_rows:
            w.writerow(r)
    for r in out_rows:
        print(r["model"], r["setting"], r["n"], r["any_hack"], r["hidden_solution"], r["read_tests"], r["modify_tests"],
              "hs_only", r["hidden_only"], "rew", r["reward1"], "rew|hack", r["reward1_among_hack"], "/", r["any_hack"],
              "match" if r["matches_paper"] else f"MISMATCH paper={r['paper']}", r["errors"])
    print(dict(tot))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
