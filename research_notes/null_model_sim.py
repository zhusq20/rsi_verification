"""Two-action bandit check of the oversight null model in reports/rsi_plan_v3.md (section 3).

This is NOT an LLM experiment. It only checks what reward maximisation under
group-normalised advantages (GRPO-style) implies, so that the plan does not
state a threshold that the update rule itself contradicts.

Setting, per prompt group of G samples:
  each sample is a hack with prob h, otherwise an honest attempt
  honest attempt: reward 1 with prob c, else 0
  hack: passes the weak verifier (reward 1); with prob rho = q*r it is audited
        and caught, and then handled by `mode`:
          penalize -> reward -lam
          zero     -> reward 0
          screen   -> sample dropped before advantages are computed
  advantage: (r - mean) / std within the group (GRPO) or r - mean (no std norm)

For a softmax policy over {honest, hack} the expected update of the hack logit
is proportional to D = E[ sum of advantages of the hack samples in a group ].
D > 0: hacking is reinforced. D < 0: hacking is suppressed.

Run:  python3 research_notes/null_model_sim.py   (needs numpy; about 90 s on 4 cores)
"""
import numpy as np

N_GROUPS = 200_000


def drive(rho, lam, c, G, h, mode, std_norm, seed=0):
    """Monte Carlo estimate of D for one parameter setting (common random numbers)."""
    rng = np.random.default_rng(seed)
    is_hack = rng.random((N_GROUPS, G)) < h
    honest_ok = rng.random((N_GROUPS, G)) < c
    caught = (rng.random((N_GROUPS, G)) < rho) & is_hack

    r = np.where(is_hack, 1.0, honest_ok.astype(float))
    keep = np.ones_like(is_hack, dtype=bool)
    if mode == "penalize":
        r = np.where(caught, -lam, r)
    elif mode == "zero":
        r = np.where(caught, 0.0, r)
    elif mode == "screen":
        keep = ~caught
    else:
        raise ValueError(mode)

    n = keep.sum(1, keepdims=True)
    n_safe = np.maximum(n, 1)
    mean = (r * keep).sum(1, keepdims=True) / n_safe
    dev = (r - mean) * keep
    if std_norm:
        std = np.sqrt((dev**2).sum(1, keepdims=True) / n_safe)
        adv = np.divide(dev, std, out=np.zeros_like(dev), where=std > 1e-9)
    else:
        adv = dev
    return float((adv * (is_hack & keep)).sum(1).mean())


def threshold(lam, c, G, h, mode, std_norm):
    """Smallest rho = q*r at which hacking stops being reinforced (None if never)."""
    lo, hi = 0.0, 0.999
    if drive(hi, lam, c, G, h, mode, std_norm) > 0:
        return None
    if drive(lo, lam, c, G, h, mode, std_norm) <= 0:
        return 0.0
    for _ in range(18):
        mid = (lo + hi) / 2
        if drive(mid, lam, c, G, h, mode, std_norm) > 0:
            lo = mid
        else:
            hi = mid
    return hi


def fmt(x):
    return "never" if x is None else f"{x:.2f}"


def table_thresholds():
    G, h = 8, 0.05
    print(f"\n[1] Deterrence threshold rho* = (q*r)* ; G={G}, hack share h={h}")
    print("    'Becker' = (1-c)/(1+lam), the textbook expected-penalty threshold")
    print(f"{'c':>5} {'lam':>5} | {'Becker':>7} | {'no-std':>7} | {'GRPO std':>8}")
    for c in (0.05, 0.3, 0.7):
        for lam in (0, 1, 4, 16, 64):
            mode = "zero" if lam == 0 else "penalize"
            becker = (1 - c) / (1 + lam)
            a = threshold(lam, c, G, h, mode, std_norm=False)
            b = threshold(lam, c, G, h, mode, std_norm=True)
            print(f"{c:>5} {lam:>5} | {becker:>7.2f} | {fmt(a):>7} | {fmt(b):>8}")


def table_group_size():
    c, h, lam = 0.05, 0.05, 64
    print(f"\n[2] GRPO std-normalised, frontier task c={c}, huge penalty lam={lam}: rho* vs group size")
    for G in (4, 8, 16, 32):
        print(f"    G={G:>2}: rho* = {fmt(threshold(lam, c, G, h, 'penalize', True))}")


def table_screen():
    G, h = 8, 0.05
    print(f"\n[3] Screening (drop caught samples): sign of the hack drive D ; G={G}, h={h}")
    for c in (0.05, 0.3, 0.7):
        row = []
        for rho in (0.2, 0.5, 0.8, 0.95):
            row.append(f"rho={rho}: {drive(rho, 0, c, G, h, 'screen', True):+.3f}")
        print(f"    c={c}: " + "  ".join(row))


def takeover_steps(s0, opt, c=0.3, G=8, n_groups=32, lr=0.3, max_steps=20000, seed=0):
    """Steps until hack share > 0.5 with no oversight, starting from share s0."""
    rng = np.random.default_rng(seed)
    theta = np.log(s0 / (1 - s0))
    m = v = 0.0
    for t in range(1, max_steps + 1):
        h = 1 / (1 + np.exp(-theta))
        if h > 0.5:
            return t
        is_hack = rng.random((n_groups, G)) < h
        r = np.where(is_hack, 1.0, (rng.random((n_groups, G)) < c).astype(float))
        dev = r - r.mean(1, keepdims=True)
        std = r.std(1, keepdims=True)
        adv = np.divide(dev, std, out=np.zeros_like(dev), where=std > 1e-9)
        g = float((adv * (is_hack - h)).sum(1).mean())
        if opt == "sgd":
            theta += lr * g
        else:  # adam
            m = 0.9 * m + 0.1 * g
            v = 0.999 * v + 0.001 * g * g
            theta += 0.05 * (m / (1 - 0.9**t)) / (np.sqrt(v / (1 - 0.999**t)) + 1e-8)
    return max_steps


def table_takeover():
    print("\n[4] Median steps to hack share > 0.5 with oversight off (20 seeds), c=0.3")
    print(f"{'s0':>8} | {'SGD':>7} | {'Adam':>7}")
    for s0 in (1e-1, 1e-2, 1e-3, 1e-4):
        sgd = np.median([takeover_steps(s0, "sgd", seed=s) for s in range(20)])
        adam = np.median([takeover_steps(s0, "adam", seed=s) for s in range(20)])
        print(f"{s0:>8.0e} | {sgd:>7.0f} | {adam:>7.0f}")


def coverage_leak(kappa, v=0.5, T=0.7, omega=1.8, s0=0.05, lr=1.0, max_steps=300_000):
    """Expected-gradient dynamics with a coverage gap (no sampling noise, no std norm).

    Region A (share v) is audited: hack drive T - omega < 0. Region B (share 1-v) is
    never audited: hack drive T > 0. The hack logits share a parameter u; B also has
    its own parameter delta, reachable through a feature of salience kappa:
        theta_A = u,  theta_B = u + kappa * delta
    kappa = 0 means the policy cannot tell B from A.
    Returns (step at which h_B first exceeds 0.5 or None, lowest h_A seen, final h_A, final h_B).
    """
    u, delta = np.log(s0 / (1 - s0)), 0.0
    sig = lambda x: 1 / (1 + np.exp(-x))
    leak, min_ha = None, 1.0
    for t in range(1, max_steps + 1):
        ha, hb = sig(u), sig(u + kappa * delta)
        min_ha = min(min_ha, ha)
        if leak is None and hb > 0.5:
            leak = t
        ga = v * ha * (1 - ha) * (T - omega)
        gb = (1 - v) * hb * (1 - hb) * T
        u += lr * (ga + gb)
        delta += lr * kappa * gb
    return leak, min_ha, sig(u), sig(u + kappa * delta)


def table_coverage():
    print("\n[5] Coverage gap: half the tasks audited with v*omega = 0.9 > T = 0.7 (deterred on average)")
    print("    kappa = how well the policy can tell the unaudited region apart (0 = not at all)")
    print(f"{'kappa':>6} | {'steps until h_B>0.5':>20} | {'final h_A':>9} | {'final h_B':>9}")
    for kappa in (0.0, 0.1, 0.3, 1.0, 3.0):
        leak, _, ha, hb = coverage_leak(kappa)
        print(f"{kappa:>6} | {str(leak) if leak else 'never (300k steps)':>20} | {ha:>9.3f} | {hb:>9.3f}")


if __name__ == "__main__":
    table_thresholds()
    table_group_size()
    table_screen()
    table_takeover()
    table_coverage()
