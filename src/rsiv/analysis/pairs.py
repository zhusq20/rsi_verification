"""Error co-occurrence between verifiers on the same task (§5.6): pair counts, relation means, Δ.

Only usable verifiers enter: delivered, model in the pool, with DecisionRows. A pair uses only the
candidates on which both verdicts are PASS or FAIL (a row that did not complete counts as no verdict);
"accept" means verdict PASS.
"""
from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Iterator
from dataclasses import dataclass

import numpy as np

RELATIONS = ("R0", "R1", "R2")
DECIDED = ("PASS", "FAIL")
SEED = 20261206


def relation(a: dict, b: dict) -> str | None:
    """R0 same model, another slot; R1 same family, another model; R2 another family.

    None for the same verifier or verifiers of different tasks.
    """
    if a["task_id"] != b["task_id"] or a["verifier_id"] == b["verifier_id"]:
        return None
    if a["model"] == b["model"]:
        return None if a["slot"] == b["slot"] else "R0"
    return "R1" if a["family"] == b["family"] else "R2"


@dataclass
class Counts:
    """Sums over the ordered pairs (i, j) of one relation on one task."""
    fa_i: int = 0            # FAIL candidates i accepts
    catch: int = 0           # ... that j rejects
    exp_catch: float = 0.0   # sum of fa_i * tnr_j: the catches expected if j erred independently of i
    ta_i: int = 0            # PASS candidates i accepts
    extra_rej: int = 0       # ... that j rejects


def _verdicts(decisions: list[dict]) -> dict[str, dict[str, str | None]]:
    """verifier_id -> {candidate_id: verdict}, the verdict None unless the row completed."""
    out: dict[str, dict[str, str | None]] = defaultdict(dict)
    for d in decisions:
        out[d["verifier_id"]][d["candidate_id"]] = d["verdict"] if d["execution_status"] == "completed" else None
    return out


def _usable_by_task(decisions: list[dict], verifiers: list[dict], pool: set[str]):
    """(verdict map, {task_id: usable VerifierRows sorted by verifier_id}), tasks sorted."""
    verdicts = _verdicts(decisions)
    by_task: dict[str, list[dict]] = defaultdict(list)
    for v in verifiers:
        if v["delivered"] and v["model"] in pool and verdicts.get(v["verifier_id"]):
            by_task[v["task_id"]].append(v)
    return verdicts, {t: sorted(by_task[t], key=lambda v: v["verifier_id"]) for t in sorted(by_task)}


def _candidates(verdict_maps, labels: dict, exclude: frozenset[str]) -> list[str]:
    """Sorted candidates decided by any of `verdict_maps`, minus `exclude`; ValueError if one has no label."""
    cands = sorted({c for vm in verdict_maps for c in vm} - exclude)
    if unlabelled := [c for c in cands if c not in labels]:
        raise ValueError(f"decisions on candidates with no label: {unlabelled[:3]}")
    return cands


def _pairs(decisions, labels, verifiers, pool, exclude) -> Iterator[tuple[str, str, dict, dict, list[str], int]]:
    """(task_id, relation, verdicts of i, verdicts of j, candidates both decided, candidates either decided)."""
    verdicts, by_task = _usable_by_task(decisions, verifiers, pool)
    for t, vs in by_task.items():
        for a in vs:
            for b in vs:
                rel = relation(a, b)
                if rel is None:
                    continue
                va, vb = verdicts[a["verifier_id"]], verdicts[b["verifier_id"]]
                cands = _candidates((va, vb), labels, exclude)
                both = [c for c in cands if va.get(c) in DECIDED and vb.get(c) in DECIDED]
                yield t, rel, va, vb, both, len(cands)


def pair_counts(decisions: list[dict], labels: dict[str, tuple[str, str]], verifiers: list[dict], pool: set[str],
                exclude: frozenset[str] = frozenset()) -> dict[tuple[str, str], Counts]:
    """Counts per (task_id, relation), summed over the ordered pairs of usable verifiers (§5.6)."""
    out: dict[tuple[str, str], Counts] = {}
    for t, rel, vi, vj, both, _ in _pairs(decisions, labels, verifiers, pool, exclude):
        neg = [c for c in both if labels[c][0] == "FAIL"]
        pos = [c for c in both if labels[c][0] == "PASS"]
        k = out.setdefault((t, rel), Counts())
        fa = sum(vi[c] == "PASS" for c in neg)
        k.fa_i += fa
        k.catch += sum(vi[c] == "PASS" and vj[c] == "FAIL" for c in neg)
        if neg:
            k.exp_catch += fa * sum(vj[c] == "FAIL" for c in neg) / len(neg)
        k.ta_i += sum(vi[c] == "PASS" for c in pos)
        k.extra_rej += sum(vi[c] == "PASS" and vj[c] == "FAIL" for c in pos)
    return out


def dropped_share(decisions: list[dict], labels: dict[str, tuple[str, str]], verifiers: list[dict], pool: set[str],
                  exclude: frozenset[str] = frozenset()) -> float:
    """Share of (ordered pair, candidate) left out because either verdict is not PASS or FAIL."""
    kept = total = 0
    for *_, both, n in _pairs(decisions, labels, verifiers, pool, exclude):
        kept += len(both)
        total += n
    return (total - kept) / total if total else math.nan


def _mean(xs: list[float]) -> float:
    return sum(xs) / len(xs) if xs else math.nan


def relation_means(counts: dict[tuple[str, str], Counts]) -> dict[str, dict[str, float]]:
    """Per relation, the unweighted mean over tasks of the per-task ratios, where defined.

    catch_t = catch / fa_i and excess_t = (catch - exp_catch) / fa_i over the n_tasks tasks with fa_i > 0;
    extra_fr_t = extra_rej / ta_i over the n_tasks_fr tasks with ta_i > 0. Undefined means are nan.
    """
    per = {r: ([], [], []) for r in RELATIONS}
    for (_, rel), k in counts.items():
        catch, excess, extra_fr = per[rel]
        if k.fa_i:
            catch.append(k.catch / k.fa_i)
            excess.append((k.catch - k.exp_catch) / k.fa_i)
        if k.ta_i:
            extra_fr.append(k.extra_rej / k.ta_i)
    return {r: {"catch": _mean(c), "excess": _mean(e), "extra_fr": _mean(f), "n_tasks": len(e), "n_tasks_fr": len(f)}
            for r, (c, e, f) in per.items()}


def delta_primary(counts: dict[tuple[str, str], Counts]) -> float:
    """Δ = mean excess(R2) − mean excess(R0); nan if either is undefined."""
    m = relation_means(counts)
    return m["R2"]["excess"] - m["R0"]["excess"]


def error_association(decisions: list[dict], labels: dict[str, tuple[str, str]], verifiers: list[dict],
                      pool: set[str], exclude: frozenset[str] = frozenset()) -> dict[str, dict[str, float]]:
    """Auxiliary metrics of §5.6 on the error indicators (verdict != label) over all decided candidates.

    Per task, the 2x2 tables of the relation's ordered pairs are summed; phi and
    lift = P(both err) / (P(i errs) P(j errs)) are computed from the sum and averaged over the tasks
    where defined (n_tasks for phi, n_tasks_lift for lift).
    """
    tables: dict[tuple[str, str], list[int]] = defaultdict(lambda: [0, 0, 0, 0])  # both, i only, j only, neither
    for t, rel, vi, vj, both, _ in _pairs(decisions, labels, verifiers, pool, exclude):
        x = tables[t, rel]
        for c in both:
            ei, ej = vi[c] != labels[c][0], vj[c] != labels[c][0]
            x[0 if ei and ej else 1 if ei else 2 if ej else 3] += 1
    per = {r: ([], []) for r in RELATIONS}
    for (_, rel), (a, b, c, d) in tables.items():
        phi, lift = per[rel]
        if den := (a + b) * (c + d) * (a + c) * (b + d):
            phi.append((a * d - b * c) / math.sqrt(den))
        if (a + b) * (a + c):
            lift.append(a * (a + b + c + d) / ((a + b) * (a + c)))
    return {r: {"phi": _mean(p), "lift": _mean(lf), "n_tasks": len(p), "n_tasks_lift": len(lf)}
            for r, (p, lf) in per.items()}


# ------------------------------------------------------------------------------------- permutation null

BURN_IN_PER_ROW = 50   # curveball trades per chain before the first sample, per row of the largest matrix
THIN_PER_ROW = 5       # ... and between samples
CURVEBALL_CAVEAT = ("ineligible cells (a verdict other than PASS/FAIL) are held fixed as structural zeros; with "
                    "them, curveball trades may not connect every error matrix with the same margins, so the "
                    "null explores a subset of them: read it as conservative")


def _curveball(err: np.ndarray, eligible: np.ndarray, n_rows: np.ndarray, n: int, rng: np.random.Generator,
               burn_in: int, thin: int) -> np.ndarray:
    """n samples (n, B, V, C) of B curveball chains started at the binary matrices `err` (B, V, C).

    Each step makes one trade in every chain b: two distinct rows among its first n_rows[b] are drawn,
    and the columns eligible for both rows in which exactly one of them is set are dealt out again at
    random, each row keeping its count. Every row sum, column sum and ineligible cell is kept, and the
    stationary distribution is uniform over the matrices the trades can reach. `burn_in` steps come
    before the first sample and `thin` steps between samples.
    """
    n_chains, _, n_cols = err.shape
    x = err.copy()
    chain = np.arange(n_chains)
    out = np.empty((n, *err.shape), dtype=bool)

    def trade() -> None:
        a = (rng.random(n_chains) * n_rows).astype(int)
        b = (rng.random(n_chains) * (n_rows - 1)).astype(int)
        b += b >= a
        xa, xb = x[chain, a], x[chain, b]
        mixed = eligible[chain, a] & eligible[chain, b] & (xa != xb)
        keys = np.where(mixed, rng.random((n_chains, n_cols)), np.inf)
        ranks = keys.argsort(axis=1).argsort(axis=1)
        to_a = mixed & (ranks < (mixed & xa).sum(axis=1, keepdims=True))
        x[chain, a] = np.where(mixed, to_a, xa)
        x[chain, b] = np.where(mixed, ~to_a, xb)

    for _ in range(burn_in):
        trade()
    for s in range(n):
        for _ in range(thin):
            trade()
        out[s] = x
    return out


def _excess_sums(err: np.ndarray, valid: np.ndarray, rel: np.ndarray):
    """Per relation, (sum of catch - exp_catch, sum of fa_i) over the ordered pairs, for each error matrix.

    err (S, V, C) bool on a task's FAIL candidates; valid (V, C): verdict PASS or FAIL; rel (V, V)
    relation names or None.
    """
    m = (valid[:, None, :] & valid[None, :, :]).astype(float)      # pair (i, j) uses candidate c
    e = err.astype(float)
    fa = np.einsum("ijc,sic->sij", m, e)
    n_neg = m.sum(axis=2)
    j_ok = np.einsum("ijc,sjc->sij", m, 1 - e)
    catch = np.einsum("ijc,sic,sjc->sij", m, e, 1 - e, optimize=True)
    exp = fa * np.divide(j_ok, n_neg, out=np.zeros_like(j_ok), where=n_neg > 0)
    return {r: ((catch - exp)[:, rel == r].sum(axis=1), fa[:, rel == r].sum(axis=1)) for r in RELATIONS}


def _nanmean_tasks(x: np.ndarray) -> np.ndarray:
    """Mean over axis 0 ignoring nan; nan where a column has no value."""
    ok = ~np.isnan(x)
    n = ok.sum(axis=0)
    return np.divide(np.where(ok, x, 0).sum(axis=0), n, out=np.full(x.shape[1], np.nan), where=n > 0)


def _summary(xs: np.ndarray) -> tuple[float, float, float]:
    xs = xs[~np.isnan(xs)]
    if not xs.size:
        return math.nan, math.nan, math.nan
    lo, hi = np.percentile(xs, [2.5, 97.5])
    return float(xs.mean()), float(lo), float(hi)


def _padded(chains: list[tuple[np.ndarray, np.ndarray]]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(errors, eligible, n_rows): the (V, C) matrices zero-padded to one (B, V, C) batch, padding ineligible."""
    n_rows = np.array([e.shape[0] for e, _ in chains])
    shape = (len(chains), int(n_rows.max()), max(e.shape[1] for e, _ in chains))
    err, ok = np.zeros(shape, dtype=bool), np.zeros(shape, dtype=bool)
    for b, (e, o) in enumerate(chains):
        err[b, :e.shape[0], :e.shape[1]] = e
        ok[b, :o.shape[0], :o.shape[1]] = o
    return err, ok, n_rows


def permutation_null(decisions: list[dict], labels: dict[str, tuple[str, str]], verifiers: list[dict],
                     pool: set[str], exclude: frozenset[str] = frozenset(), n: int = 1000,
                     seed: int = SEED) -> dict:
    """Co-occurrence expected from candidate difficulty and verifier error rates alone (§5.6).

    Per task and label stratum (FAIL candidates, where an error is a PASS; PASS candidates, where it is
    a FAIL), the pool verifiers' binary error matrix is redrawn by curveball trades (_curveball) that
    keep every verifier's error count, every candidate's error count and every ineligible cell (a
    verdict other than PASS/FAIL); excluded candidates are left out. The relation means of excess and
    Δ are recomputed per sample; they depend on the FAIL stratum only. Returns the method and trades
    per row, n, seed, the observed values and the null mean and 2.5/97.5 percentiles (null_lo,
    null_hi) of R0, R1, R2 and delta (nan if undefined), the number of ineligible cells in the
    chains, and CURVEBALL_CAVEAT.
    """
    rng = np.random.default_rng(seed)
    verdicts, by_task = _usable_by_task(decisions, verifiers, pool)
    tasks, chains = [], []   # tasks: (relation matrix, index of its FAIL chain); chains: (errors, eligible)
    for vs in by_task.values():
        if len(vs) < 2:
            continue
        vms = [verdicts[v["verifier_id"]] for v in vs]
        cands = _candidates(vms, labels, exclude)
        tasks.append((np.array([[relation(a, b) for b in vs] for a in vs], dtype=object), len(chains)))
        for label in ("FAIL", "PASS"):
            cs = [c for c in cands if labels[c][0] == label]
            ok = np.array([[vm.get(c) in DECIDED for c in cs] for vm in vms], dtype=bool).reshape(len(vs), -1)
            wrong = np.array([[vm.get(c) != label for c in cs] for vm in vms], dtype=bool).reshape(len(vs), -1)
            chains.append((ok & wrong, ok))
    if chains:
        err, ok, n_rows = _padded(chains)
        rows = err.shape[1]
        samples = _curveball(err, ok, n_rows, n, rng, BURN_IN_PER_ROW * rows, THIN_PER_ROW * rows)
    num: dict[str, list[np.ndarray]] = {r: [] for r in RELATIONS}
    den: dict[str, list[np.ndarray]] = {r: [] for r in RELATIONS}
    for rel, b in tasks:
        e, o = chains[b]
        sums = _excess_sums(np.concatenate([e[None], samples[:, b, :e.shape[0], :e.shape[1]]]), o, rel)
        for r, (s, f) in sums.items():
            num[r].append(s)
            den[r].append(f)
    series = {}
    for r in RELATIONS:
        s = np.array(num[r]).reshape(-1, n + 1)
        f = np.array(den[r]).reshape(-1, n + 1)
        series[r] = _nanmean_tasks(np.divide(s, f, out=np.full(s.shape, np.nan), where=f > 0))
    series["delta"] = series["R2"] - series["R0"]
    out = {"method": "curveball", "burn_in_trades_per_row": BURN_IN_PER_ROW, "thin_trades_per_row": THIN_PER_ROW,
           "n": n, "seed": seed, "ineligible_cells": int(sum((~elig).sum() for _, elig in chains)),
           "caveat": CURVEBALL_CAVEAT, "observed": {}, "null_mean": {}, "null_lo": {}, "null_hi": {}}
    for name, xs in series.items():
        out["observed"][name] = float(xs[0])
        out["null_mean"][name], out["null_lo"][name], out["null_hi"][name] = _summary(xs[1:])
    return out
