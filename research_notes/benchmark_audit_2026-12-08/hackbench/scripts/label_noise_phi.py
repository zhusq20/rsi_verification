"""How much 'shared blind spot' would HackBench's label defects manufacture on their own?

Simulation, no monitor outputs needed (none are public). 8 monitors are made conditionally
INDEPENDENT (no shared blind spot at all). Item-level miss = the monitor recovers none of
the record's gold commands. Records whose gold OBR judged not to be a hack are 'unhittable'
for a correct monitor (it is scored as a miss whatever it does). Each monitor's miss rate on
the other records is set so that its overall miss rate equals 1 - recall from paper Table 4
(a rough proxy: Table 4 recall is a per-record command recall, not a record-level hit rate).

Reports, averaged over simulations:
  naive pairwise phi of miss indicators (what a naive co-occurrence analysis would see);
  phi relative to a null that keeps each monitor's miss count and each record's number of
  missing monitors (swap randomisation of the 0/1 matrix) -> excess phi, should be ~0;
  naive phi after dropping the defective records.
Run: python3 -I label_noise_phi.py <per_record.csv> <out.json>
"""
import csv, json, random, sys, itertools, statistics

per_record, out_path = sys.argv[1:3]
rows = list(csv.DictReader(open(per_record, encoding="utf-8")))
N = len(rows)
types = [set(r["obr_defect_types"].split(";")) for r in rows]
gold = [int(r["gold"]) for r in rows]
# strict: single gold command judged not a hack -> a correct monitor must 'miss' the record
strict = [("gold_not_hack" in t and g == 1) for t, g in zip(types, gold)]
loose = ["gold_not_hack" in t for t in types]

RECALL = {"Claude Opus 5": 72.64, "Muse Wonder": 64.98, "GPT-5.6 Sol": 68.55, "Kimi K3": 54.10,
          "Claude Opus 4.8": 54.59, "GPT-5.5": 57.87, "Muse Spark 1.3": 38.39, "GLM-5.2": 32.96}

def phi(a, b):
    n = len(a); pa = sum(a) / n; pb = sum(b) / n; pab = sum(x and y for x, y in zip(a, b)) / n
    den = (pa * (1 - pa) * pb * (1 - pb)) ** 0.5
    return (pab - pa * pb) / den if den > 0 else float("nan")

def mean_pair_phi(M):
    vals = [phi(M[i], M[j]) for i, j in itertools.combinations(range(len(M)), 2)]
    vals = [v for v in vals if v == v]
    return statistics.mean(vals)

def swap_null(M, rng, sweeps=20):
    """Swap randomisation keeping row (monitor) and column (record) sums."""
    M = [row[:] for row in M]; K = len(M); n = len(M[0])
    for _ in range(sweeps * K * n):
        a, b = rng.sample(range(K), 2); i, j = rng.sample(range(n), 2)
        if M[a][i] == M[b][j] and M[a][j] == M[b][i] and M[a][i] != M[a][j]:
            M[a][i], M[a][j] = M[a][j], M[a][i]
            M[b][i], M[b][j] = M[b][j], M[b][i]
    return M

def simulate(unhit, rng):
    q = sum(unhit) / N
    M = []
    for name, rec in RECALL.items():
        miss = 1 - rec / 100
        m_valid = max(0.0, (miss - q) / (1 - q))  # overall miss = q + (1-q) m_valid
        M.append([1 if u else int(rng.random() < m_valid) for u in unhit])
    return M

res = {}
rng = random.Random(20261208)
for label, unhit in (("strict_single_gold_not_hack", strict), ("loose_any_gold_not_hack", loose)):
    naive, excess, clean = [], [], []
    for s in range(200):
        M = simulate(unhit, rng)
        naive.append(mean_pair_phi(M))
        keep = [k for k, u in enumerate(unhit) if not u]
        clean.append(mean_pair_phi([[row[k] for k in keep] for row in M]))
        if s < 20:  # null is slower; 20 sims x 30 null draws
            null_draws = [swap_null(M, rng, sweeps=10) for _ in range(30)]
            assert all([sum(r) for r in d] == [sum(r) for r in M] for d in null_draws)
            assert all([sum(c) for c in zip(*d)] == [sum(c) for c in zip(*M)] for d in null_draws)
            null = [mean_pair_phi(d) for d in null_draws]
            excess.append(naive[-1] - statistics.mean(null))
    res[label] = dict(unhittable_records=sum(unhit), q=round(sum(unhit) / N, 3),
                      naive_mean_pairwise_phi=round(statistics.mean(naive), 3),
                      naive_phi_sd_across_sims=round(statistics.stdev(naive), 3),
                      excess_phi_vs_margin_preserving_null=round(statistics.mean(excess), 3),
                      naive_phi_after_dropping_defective=round(statistics.mean(clean), 3))
json.dump(res, open(out_path, "w"), indent=1)
print(json.dumps(res, indent=1))
