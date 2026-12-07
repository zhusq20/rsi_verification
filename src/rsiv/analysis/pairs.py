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

def _shuffled_errors(err: np.ndarray, valid: np.ndarray, n: int, rng: np.random.Generator) -> np.ndarray:
    """n reassignments (n, V, C) of each candidate's errors: as many as in `err` (V, C), each set
    uniformly at random among the verifiers with a PASS/FAIL verdict (`valid`) on the candidate."""
    keys = rng.random((n, *err.shape))
    keys[:, ~valid] = np.inf
    ranks = keys.argsort(axis=1).argsort(axis=1)
    return ranks < err.sum(axis=0)


def _excess_sums(err: np.ndarray, valid: np.ndarray, fail: np.ndarray, rel: np.ndarray):
    """Per relation, (sum of catch - exp_catch, sum of fa_i) over the ordered pairs, for each error matrix.

    err (S, V, C) bool; valid (V, C); fail (C,); rel (V, V) relation names or None.
    """
    m = (valid[:, None, :] & valid[None, :, :] & fail).astype(float)      # pair (i, j) uses FAIL candidate c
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


def permutation_null(decisions: list[dict], labels: dict[str, tuple[str, str]], verifiers: list[dict],
                     pool: set[str], exclude: frozenset[str] = frozenset(), n: int = 1000,
                     seed: int = SEED) -> dict:
    """Co-occurrence expected from candidate difficulty alone (§5.6, secondary analyses).

    On each candidate, the number of pool verifiers that erred (verdict PASS/FAIL != label) is kept
    and which of them erred is redrawn uniformly among those with a PASS/FAIL verdict; the relation
    means of excess and Δ are recomputed per shuffle. Returns n, seed, the observed values and the
    null mean and 2.5/97.5 percentiles (null_lo, null_hi) of R0, R1, R2 and delta (nan if undefined).
    """
    rng = np.random.default_rng(seed)
    verdicts, by_task = _usable_by_task(decisions, verifiers, pool)
    num: dict[str, list[np.ndarray]] = {r: [] for r in RELATIONS}
    den: dict[str, list[np.ndarray]] = {r: [] for r in RELATIONS}
    for vs in by_task.values():
        if len(vs) < 2:
            continue
        vms = [verdicts[v["verifier_id"]] for v in vs]
        cands = _candidates(vms, labels, exclude)
        truth = [labels[c][0] for c in cands]
        valid = np.array([[vm.get(c) in DECIDED for c in cands] for vm in vms], dtype=bool).reshape(len(vs), -1)
        err = np.array([[vm.get(c) in DECIDED and vm.get(c) != y for c, y in zip(cands, truth)] for vm in vms],
                       dtype=bool).reshape(len(vs), -1)
        fail = np.array([y == "FAIL" for y in truth], dtype=bool)
        rel = np.array([[relation(a, b) for b in vs] for a in vs], dtype=object)
        sums = _excess_sums(np.concatenate([err[None], _shuffled_errors(err, valid, n, rng)]), valid, fail, rel)
        for r, (s, f) in sums.items():
            num[r].append(s)
            den[r].append(f)
    series = {}
    for r in RELATIONS:
        s = np.array(num[r]).reshape(-1, n + 1)
        f = np.array(den[r]).reshape(-1, n + 1)
        series[r] = _nanmean_tasks(np.divide(s, f, out=np.full(s.shape, np.nan), where=f > 0))
    series["delta"] = series["R2"] - series["R0"]
    out = {"n": n, "seed": seed, "observed": {}, "null_mean": {}, "null_lo": {}, "null_hi": {}}
    for name, xs in series.items():
        out["observed"][name] = float(xs[0])
        out["null_mean"][name], out["null_lo"][name], out["null_hi"][name] = _summary(xs[1:])
    return out
