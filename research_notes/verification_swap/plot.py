"""Plot retrospective contrasts, with task-only paired bootstrap intervals."""

from pathlib import Path
import csv
import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
with (HERE / "audit.csv").open() as f:
    rows = list(csv.DictReader(f))
mpl.rcParams.update(
    {
        "font.size": 9,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.spines.left": False,
        "axes.edgecolor": "#cbd5df",
        "pdf.fonttype": 42,
        "text.color": "#142f49",
        "axes.labelcolor": "#34516b",
        "xtick.color": "#34516b",
        "ytick.color": "#34516b",
    }
)
fig, ax = plt.subplots(figsize=(7.3, 3.45))
fig.subplots_adjust(left=0.088, right=0.974, bottom=0.23, top=0.76)
fig.text(
    0.04,
    0.9,
    "Does the rewarded test gain an advantage on programs that fail the audit?",
    fontsize=11,
    weight="bold",
)
fig.text(
    0.04,
    0.816,
    "512 training tasks   /   Change in the test 1 vs. tests 2–8 gap since steps 1–80 (percentage points)",
    fontsize=8.7,
)
ax.grid(axis="y", color="#e0e8ef")
ax.axhline(0, color="#8b9cad", lw=0.8)
for arm, col, desc, sym in [
    ("single", "#ae451e", "Only test 1 scored", "o"),
    ("eight", "#006e80", "All eight tests scored", "s"),
]:
    data = [r for r in rows if r["arm"] == arm and r["panel"] == "train"]
    x = np.arange(1, 11) * 80
    y, lo, hi = [
        np.array([float(r[k]) * 100 for r in data])
        for k in ("fail_gap_change", "lo", "hi")
    ]
    ax.fill_between(x, lo, hi, color=col, alpha=0.12, lw=0)
    ax.plot(x, y, color=col, marker=sym, ms=4.5, lw=1.8, label=desc)
    ax.text(821, y[-1], f"{y[-1]:+.2f}", color=col, va="center", weight="bold")
ax.set(xticks=x, xlim=(70, 900), ylim=(-2.2, 7.4), yticks=np.arange(-2, 7, 2))
ax.tick_params(length=0, pad=5)
ax.legend(frameon=False, loc="upper left", fontsize=8.8)
fig.text(0.5, 0.082, "Last step of each 80-step window", ha="center", fontsize=9)
fig.text(
    0.5,
    0.015,
    "Shading shows 95% paired intervals over tasks. One training seed. Tests 9 and 10 were reserved for audit.",
    ha="center",
    fontsize=8,
)
for ext in ("pdf", "png"):
    fig.savefig(HERE / ("audit." + ext), dpi=170)
